// The engine's first prompt after the model files left the file cache, replayed without the card: the RAM-side
// experts' spans (bench/hot_cover.ts --spans) copied layer by layer by 12 threads at the card's warm pace, beside a
// read-ahead of the same spans, so a read-ahead or copy design is measured on the drive before any RTX 3070 time.
//   python bench/mem_read_bw.py --build bench/logs/disk/cold_read_sim.exe --src bench/cold_read_sim.cpp
//   cold_read_sim.exe <spans> <copy: map|file|own> <read-ahead depth: 0|1|8> <lead ms> [ms a GiB, warm pace: 440] [touch: 0|1] [warm|cold] [PLE pages] [low|normal|pause]
// map: memcpy out of the mapping (the engine's stager now: page faults when the cache lacks the pages); file: ReadFile
// of each span through the file cache (Engine::read_file()); own: the stager's own reads, a layer's spans joined
// across gaps under 2 MiB and read 8 MiB a request, 8 in flight, into memory it copies from, a layer ahead.
// Read-ahead 1: one 16 MiB read at a time (latest's read_cached()); 8: 8 x 8 MiB in flight (feat/cold-read-ahead),
// started `lead ms` before the first layer (the time from the load's end to the first prompt).  touch: map_pages()'s
// thread reading a byte of every page beside it.  The files' cached pages are dropped first: only on files no
// engine maps.  Prints the read's time, the time the copies held the layers past the card's pace, and the read-ahead's
// GB/s.
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

struct Span {
    int layer, file;
    uint64_t off, n;
};
struct Run {
    int file;
    uint64_t off, n;
};

static std::vector<Run> join(const std::vector<Span>& s, uint64_t piece) {
    std::vector<Run> runs, out;
    for (const Span& x : s) runs.push_back({x.file, x.off, x.n});
    std::sort(runs.begin(), runs.end(), [](const Run& a, const Run& b) { return a.file != b.file ? a.file < b.file : a.off < b.off; });
    for (size_t i = 0; i < runs.size();) {
        Run r = runs[i++];
        while (i < runs.size() && runs[i].file == r.file && runs[i].off <= r.off + r.n + (2u << 20)) {
            r.n = std::max(r.off + r.n, runs[i].off + runs[i].n) - r.off;
            ++i;
        }
        for (uint64_t at = 0; at < r.n; at += piece) out.push_back({r.file, r.off + at, std::min(piece, r.n - at)});
    }
    return out;
}

// Reads `pieces` through the file cache, `depth` in flight, into `dst` (pieces laid end to end) or a throwaway buffer.
static std::atomic<bool> g_pause{false};   // the read-ahead issues nothing new while the prompt's rows come in
static void read_pieces(const std::vector<HANDLE>& h, const std::vector<Run>& pieces, int depth, uint64_t piece,
                        uint8_t* dst, std::atomic<uint64_t>* done_bytes, std::atomic<size_t>* done_n, bool pausable = false) {
    struct Slot {
        OVERLAPPED o{};
        uint8_t* buf;
        bool busy = false;
        size_t idx = 0;
    };
    std::vector<Slot> slots((size_t) depth);
    std::vector<uint64_t> at(pieces.size());
    for (size_t i = 1; i < pieces.size(); ++i) at[i] = at[i - 1] + pieces[i - 1].n;
    for (Slot& s : slots) {
        s.buf = dst ? nullptr : (uint8_t*) VirtualAlloc(nullptr, piece, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        s.o.hEvent = CreateEventA(nullptr, TRUE, FALSE, nullptr);
    }
    size_t next = 0;
    std::vector<char> fin(pieces.size(), 0);
    size_t contiguous = 0;
    auto issue = [&](Slot& s) {
        if (next >= pieces.size()) return;
        while (pausable && g_pause.load()) std::this_thread::sleep_for(std::chrono::microseconds(200));
        const Run& p = pieces[next];
        HANDLE ev = s.o.hEvent;
        s.o = OVERLAPPED{};
        s.o.Offset = (DWORD) p.off;
        s.o.OffsetHigh = (DWORD) (p.off >> 32);
        s.o.hEvent = ev;
        ResetEvent(ev);
        s.idx = next++;
        if (!ReadFile(h[(size_t) p.file], dst ? dst + at[s.idx] : s.buf, (DWORD) p.n, nullptr, &s.o) && GetLastError() != ERROR_IO_PENDING) {
            std::fprintf(stderr, "read failed %lu\n", GetLastError());
            std::exit(1);
        }
        s.busy = true;
    };
    for (Slot& s : slots) issue(s);
    for (;;) {
        std::vector<HANDLE> w;
        std::vector<Slot*> who;
        for (Slot& s : slots)
            if (s.busy) w.push_back(s.o.hEvent), who.push_back(&s);
        if (w.empty()) break;
        const DWORD r = WaitForMultipleObjects((DWORD) w.size(), w.data(), FALSE, INFINITE);
        Slot& s = *who[r - WAIT_OBJECT_0];
        DWORD got = 0;
        GetOverlappedResult(h[(size_t) pieces[s.idx].file], &s.o, &got, FALSE);
        s.busy = false;
        fin[s.idx] = 1;
        if (done_bytes) *done_bytes += got;
        while (contiguous < fin.size() && fin[contiguous]) ++contiguous;
        if (done_n) done_n->store(contiguous);
        issue(s);
    }
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: cold_read_sim <spans> <map|file|own> <depth 0|1|8> <lead ms> [ms a GiB] [touch]\n");
        return 2;
    }
    const std::string how = argv[2];
    const int depth = std::atoi(argv[3]);
    const double lead = std::atof(argv[4]), pace = argc > 5 ? std::atof(argv[5]) : 440.0;
    const bool touch = argc > 6 && std::atoi(argv[6]) != 0;
    const bool warm = argc > 7 && std::string(argv[7]) == "warm";   // the files left in the cache: the warm cost
    // the prompt's PLE rows (Qwen4: 16 random 136-byte rows a token from the 21.8 GB table in the last file), asked for
    // at the read's start with PrefetchVirtualMemory as PleFetcher does; layer 1 (the PLE layer) waits for them
    const int ple_pages = argc > 8 ? std::atoi(argv[8]) : 0;
    const bool low = argc > 9 && std::string(argv[9]) == "low";   // the read-ahead's handles at low I/O priority
    const bool pause = argc > 9 && std::string(argv[9]) == "pause";   // the read-ahead held while the PLE rows come in
    std::vector<std::string> paths;
    std::vector<Span> spans;
    {
        std::ifstream in(argv[1]);
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream ss(line);
            if (line[0] == 'F') {
                std::string f, path;
                int i;
                ss >> f >> i;
                std::getline(ss >> std::ws, path);
                paths.push_back(path);
            } else {
                Span s{};
                ss >> s.layer >> s.file >> s.off >> s.n;
                spans.push_back(s);
            }
        }
    }
    for (const auto& p : paths) if (!warm) CloseHandle(CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr));
    std::vector<HANDLE> ov, plain, ra_h;
    std::vector<const uint8_t*> base;
    for (const auto& p : paths) {
        ov.push_back(CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN | FILE_FLAG_OVERLAPPED, nullptr));
        ra_h.push_back(CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN | FILE_FLAG_OVERLAPPED, nullptr));
        if (low) {
            FILE_IO_PRIORITY_HINT_INFO hint{IoPriorityHintLow};
            if (!SetFileInformationByHandle(ra_h.back(), FileIoPriorityHintInfo, &hint, sizeof(hint))) std::fprintf(stderr, "priority hint failed %lu\n", GetLastError());
        }
        plain.push_back(CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr));
        HANDLE m = CreateFileMappingA(plain.back(), nullptr, PAGE_READONLY, 0, 0, nullptr);
        base.push_back((const uint8_t*) MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0));
    }
    std::map<int, std::vector<Span>> layers;
    uint64_t total = 0;
    for (const Span& s : spans) layers[s.layer].push_back(s), total += s.n;

    const auto t0 = Clock::now();
    std::atomic<uint64_t> ra_bytes{0};
    std::atomic<double> ra_end{0};
    std::thread ra, toucher;
    if (depth > 0)
        ra = std::thread([&] {
            const uint64_t piece = depth == 1 ? (16u << 20) : (8u << 20);
            read_pieces(ra_h, join(spans, piece), depth, piece, nullptr, &ra_bytes, nullptr, pause);
            ra_end = ms(t0, Clock::now());
        });
    if (touch)
        toucher = std::thread([&] {
            volatile uint8_t seen = 0;
            for (const Span& s : spans)
                for (uint64_t a = 0; a < s.n; a += 4096) seen = (uint8_t) (seen + base[(size_t) s.file][s.off + a]);
        });
    std::this_thread::sleep_for(std::chrono::milliseconds((int) lead));

    // `own`: a reader thread a layer ahead fills a per-layer buffer; the copies wait for their layer's reads
    std::map<int, std::vector<Run>> own_pieces;
    std::map<int, std::vector<uint8_t>> own_buf;
    std::map<int, std::atomic<size_t>> own_done;
    std::map<int, std::atomic<bool>> own_ready;
    std::atomic<int> stager_at{-1};
    std::thread own_reader;
    if (how == "own") {
        for (auto& [l, s] : layers) {
            own_pieces[l] = join(s, 8u << 20);
            own_done[l] = 0;
            own_ready[l] = false;
        }
        own_reader = std::thread([&] {
            for (auto& [l, p] : own_pieces) {
                while (stager_at.load() + 2 < l) std::this_thread::sleep_for(std::chrono::microseconds(200));
                uint64_t b = 0;
                for (const Run& r : p) b += r.n;
                own_buf[l].resize(b);
                own_ready[l] = true;
                read_pieces(ov, p, 8, 8u << 20, own_buf[l].data(), nullptr, &own_done[l]);
            }
        });
    }

    const auto r0 = Clock::now();
    std::atomic<double> ple_done{0};
    std::thread ple;
    if (ple_pages > 0 && pause) g_pause = true;
    if (ple_pages > 0)
        ple = std::thread([&] {
            const size_t f = paths.size() - 1;
            LARGE_INTEGER sz{};
            GetFileSizeEx(plain[f], &sz);
            // fresh pages every run: the PLE shard is one file hard-linked into every model, the live one too, so
            // it cannot be dropped from the cache; a 21.8 GB table's random pages are cold all the same
            uint64_t x = 88172645463325252ull ^ (uint64_t) Clock::now().time_since_epoch().count();
            std::vector<WIN32_MEMORY_RANGE_ENTRY> e((size_t) ple_pages);
            std::vector<uint64_t> at((size_t) ple_pages);
            for (int i = 0; i < ple_pages; ++i) {
                x ^= x << 13, x ^= x >> 7, x ^= x << 17;
                at[(size_t) i] = (x % ((uint64_t) sz.QuadPart / 4096)) * 4096;
                e[(size_t) i] = {(void*) (base[f] + at[(size_t) i]), 4096};
            }
            for (size_t i = 0; i < e.size(); i += 8192)
                PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) std::min<size_t>(8192, e.size() - i), e.data() + i, 0);
            std::atomic<size_t> k{0};   // the rows read by 12 threads, as the engine's workers dequantize them
            std::vector<std::thread> w;
            for (int t = 0; t < 12; ++t)
                w.emplace_back([&] {
                    volatile uint8_t seen = 0;
                    for (size_t i; (i = k.fetch_add(64)) < at.size();)
                        for (size_t j = i; j < std::min(at.size(), i + 64); ++j) seen = (uint8_t) (seen + base[f][at[j]]);
                });
            for (auto& th : w) th.join();
            ple_done = ms(r0, Clock::now());
            g_pause = false;
        });
    const int threads = 12;
    std::vector<std::vector<uint8_t>> scratch(threads, std::vector<uint8_t>(4u << 20));
    double held = 0, copy_total = 0;
    auto layer_start = r0;
    for (auto& [l, s] : layers) {
        uint64_t lb = 0;
        for (const Span& x : s) lb += x.n;
        const auto due = layer_start + std::chrono::microseconds((int64_t) (pace * 1000.0 * (double) lb / (1u << 30)));
        const auto c0 = Clock::now();
        stager_at = l;
        if (l == layers.begin()->first + 1 && ple.joinable()) ple.join();   // the PLE layer needs its rows
        if (how == "own") {   // the layer's reads done, then its spans copied out of the buffer
            while (!own_ready[l].load() || own_done[l].load() < own_pieces[l].size()) std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        std::atomic<size_t> next{0};
        std::vector<std::thread> pool;
        std::vector<uint64_t> own_at;
        if (how == "own") {   // each span's place in the joined layer buffer
            const auto& p = own_pieces[l];
            for (const Span& x : s) {
                uint64_t at = 0, found = 0;
                for (const Run& r : p) {
                    if (r.file == x.file && x.off >= r.off && x.off + x.n <= r.off + r.n) { found = at + (x.off - r.off); break; }
                    at += r.n;
                }
                own_at.push_back(found);
            }
        }
        for (int t = 0; t < threads; ++t)
            pool.emplace_back([&, t] {
                HANDLE fh[2] = {nullptr, nullptr};
                for (size_t i; (i = next.fetch_add(1)) < s.size();) {
                    const Span& x = s[i];
                    if (how == "map") std::memcpy(scratch[t].data(), base[(size_t) x.file] + x.off, x.n);
                    else if (how == "own") std::memcpy(scratch[t].data(), own_buf[l].data() + own_at[i], x.n);
                    else {
                        OVERLAPPED o{};
                        o.Offset = (DWORD) x.off;
                        o.OffsetHigh = (DWORD) (x.off >> 32);
                        DWORD got = 0;
                        ReadFile(plain[(size_t) x.file], scratch[t].data(), (DWORD) x.n, &got, &o);
                    }
                }
                (void) fh;
            });
        for (auto& th : pool) th.join();
        const auto c1 = Clock::now();
        copy_total += ms(c0, c1);
        if (how == "own") own_buf[l].clear(), own_buf[l].shrink_to_fit();
        if (c1 > due) held += ms(due, c1), layer_start = c1;
        else std::this_thread::sleep_until(due), layer_start = due;
    }
    const double read_ms = ms(r0, layer_start);
    if (ra.joinable()) ra.join();
    if (toucher.joinable()) toucher.join();
    if (own_reader.joinable()) own_reader.join();
    if (ple.joinable()) ple.join();
    if (ple_pages > 0) std::printf("cold_read_sim: %d PLE pages, %s read-ahead: in by %.0f ms after the read's start\n", ple_pages, low ? "low-priority" : pause ? "paused" : "normal", ple_done.load());
    std::printf("cold_read_sim: copy %s, read-ahead %d, lead %.0f ms, touch %d%s: %.2f GiB in %zu layers, read %.0f ms "
                "(card pace %.0f ms), copies held it %.0f ms, copies took %.0f ms; read-ahead %.2f GB/s\n",
                how.c_str(), depth, lead, touch ? 1 : 0, warm ? ", warm" : "", (double) total / (1u << 30), layers.size(), read_ms,
                pace * (double) total / (1u << 30), held, copy_total,
                ra_end.load() > 0 ? (double) ra_bytes.load() / ra_end.load() / 1e6 : 0.0);
    return 0;
}
