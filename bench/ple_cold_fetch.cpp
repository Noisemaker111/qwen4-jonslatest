// The PLE layer's wait on a cold table, off the card: Qwen4's prompt read fetches its PLE rows (16 x 136-byte rows a
// token, random in the 21.8 GB table, model shard 2) the way the engine does, then 12 threads read them pack by pack as
// layer 1's prepare_ple() does. Live (2026-12-09) that wait was 20.4-33.6 s for a 14-16K OpenCode prompt with shard 2 out
// of the file cache, while bench/ple_fetch_bw.cpp brought the same number of pages in 0.9-2.5 s: this replays the
// engine's own order (a fetcher thread asking pack after pack, the readers starting ~layer 0 later) beside other ways.
//   bun bench/ple_pages.ts <prompt.ids> --rows <rows.bin> [--remap <seed>]    (the rows' file offsets, by the engine's hash)
//   python bench/mem_read_bw.py --build bench/logs/disk/ple_cold_fetch.exe --src bench/ple_cold_fetch.cpp
//   ple_cold_fetch.exe <PLE shard> <rows.bin> <engine|nofetch|one|wait|read> [layer 0 ms: 150] [pack: 2048] [threads: 12]
// engine:  PleFetcher as built: one job a pack (PrefetchVirtualMemory, 8,192 ranges a call) on its own thread; readers
//          start after `layer 0 ms` and fault whatever has not come in yet
// nofetch: no prefetch at all (the readers fault every page)
// one:     every pack's pages in one sorted list, asked for at once on the fetcher thread; readers as engine
// wait:    engine's jobs, but a pack's readers wait until its job's PrefetchVirtualMemory calls have returned
// read:    the pages read through the file cache with 64 overlapped 4 KiB ReadFile calls, a pack's readers wait for it
// Prints per-pack wait and the total from the read's start to the last pack's rows read. The shard must be out of the
// file cache (bench/cold_start.drop_from_file_cache with nothing mapping it) or the rows fresh (--remap).
// PLE_IO_PRIORITY=0|1|2 (very low, low, normal) and PLE_MEM_PRIORITY=1..5: this process's disk and memory priority, as
// an engine inherits them from the gateway (started by Task Scheduler: Low disk, memory priority 2; 2026-12-09).
#define NOMINMAX
#define _WIN32_WINNT 0x0A00
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

constexpr int kHeads = 16;
constexpr uint64_t kRow = 136, kPage = 4096;
using Range = std::pair<uintptr_t, size_t>;

static std::vector<Range> pages_of(const uint8_t* base, const uint64_t* rows, size_t n) {   // Qwen4::ple_pages()
    std::vector<uintptr_t> pg;
    pg.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        const uintptr_t a = (uintptr_t) base + rows[i];
        pg.push_back(a / kPage);
        pg.push_back((a + kRow - 1) / kPage);
    }
    std::sort(pg.begin(), pg.end());
    pg.erase(std::unique(pg.begin(), pg.end()), pg.end());
    std::vector<Range> out;
    for (size_t i = 0; i < pg.size();) {
        size_t j = i + 1;
        while (j < pg.size() && pg[j] == pg[j - 1] + 1) ++j;
        out.emplace_back(pg[i] * kPage, (j - i) * kPage);
        i = j;
    }
    return out;
}

static void pvm(const std::vector<Range>& r) {   // PleFetcher::fetch()
    constexpr size_t kBatch = 8192;
    std::vector<WIN32_MEMORY_RANGE_ENTRY> e;
    for (size_t i = 0; i < r.size(); i += kBatch) {
        const size_t m = std::min(kBatch, r.size() - i);
        e.resize(m);
        for (size_t j = 0; j < m; ++j) e[j] = {(void*) r[i + j].first, r[i + j].second};
        (void) PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) m, e.data(), 0);
    }
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: ple_cold_fetch <PLE shard> <rows.bin> <engine|nofetch|one|wait|read> [layer0 ms] [pack] [threads]\n");
        return 2;
    }
    const std::string how = argv[3];
    if (const char* v = std::getenv("PLE_IO_PRIORITY")) {
        using Set = LONG(NTAPI*)(HANDLE, ULONG, PVOID, ULONG);
        auto set = (Set) (void*) GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtSetInformationProcess");
        ULONG want = (ULONG) std::atoi(v);
        if (set(GetCurrentProcess(), 33, &want, sizeof want) != 0) std::fprintf(stderr, "ple_cold_fetch: I/O priority not set\n");
    }
    if (const char* v = std::getenv("PLE_MEM_PRIORITY")) {
        MEMORY_PRIORITY_INFORMATION mp{(ULONG) std::atoi(v)};
        if (!SetProcessInformation(GetCurrentProcess(), ProcessMemoryPriority, &mp, sizeof mp))
            std::fprintf(stderr, "ple_cold_fetch: memory priority not set\n");
    }
    const int layer0_ms = argc > 4 ? std::atoi(argv[4]) : 150, pack = argc > 5 ? std::atoi(argv[5]) : 2048,
              nthreads = argc > 6 ? std::atoi(argv[6]) : 12;
    std::vector<uint64_t> rows;
    {
        FILE* f = std::fopen(argv[2], "rb");
        if (!f) return 3;
        uint64_t v;
        while (std::fread(&v, 8, 1, f) == 1) rows.push_back(v);
        std::fclose(f);
    }
    const size_t tokens = rows.size() / kHeads;
    const size_t npacks = (tokens + pack - 1) / pack;
    HANDLE fh = CreateFileA(argv[1], GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) return 4;
    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    const auto* base = (const uint8_t*) MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!base) return 5;

    std::vector<std::vector<Range>> job(npacks);
    size_t all_pages = 0;
    for (size_t p = 0; p < npacks; ++p) {
        const size_t t0 = p * pack, t1 = std::min(tokens, t0 + pack);
        job[p] = pages_of(base, rows.data() + t0 * kHeads, (t1 - t0) * kHeads);
        for (auto& r : job[p]) all_pages += r.second / kPage;
    }

    std::mutex mu;
    std::condition_variable cv;
    std::vector<char> ready(npacks, 0);
    std::vector<double> fetched_at(npacks, 0);
    const auto t0 = Clock::now();
    std::thread fetcher([&] {
        if (how == "engine" || how == "wait") {
            for (size_t p = 0; p < npacks; ++p) {
                pvm(job[p]);
                std::lock_guard<std::mutex> l(mu);
                ready[p] = 1, fetched_at[p] = ms(t0, Clock::now());
                cv.notify_all();
            }
        } else if (how == "one") {
            std::vector<Range> u;
            for (auto& j : job) u.insert(u.end(), j.begin(), j.end());
            std::sort(u.begin(), u.end());
            pvm(u);
            std::lock_guard<std::mutex> l(mu);
            for (size_t p = 0; p < npacks; ++p) ready[p] = 1, fetched_at[p] = ms(t0, Clock::now());
            cv.notify_all();
        } else if (how == "read") {
            HANDLE h = CreateFileA(argv[1], GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                   FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED, nullptr);
            constexpr int D = 64;
            OVERLAPPED ov[D];
            HANDLE ev[D];
            static uint8_t buf[D][kPage];
            for (auto& e : ev) e = CreateEventA(nullptr, TRUE, FALSE, nullptr);
            for (size_t p = 0; p < npacks; ++p) {
                std::vector<uint64_t> at;
                for (auto& r : job[p])
                    for (size_t o = 0; o < r.second; o += kPage) at.push_back(r.first - (uintptr_t) base + o);
                size_t next = 0;
                bool busy[D] = {};
                auto issue = [&](int i) {
                    while (next < at.size()) {
                        ov[i] = OVERLAPPED{};
                        ov[i].Offset = (DWORD) at[next], ov[i].OffsetHigh = (DWORD) (at[next] >> 32), ov[i].hEvent = ev[i];
                        ResetEvent(ev[i]);
                        ++next;
                        if (ReadFile(h, buf[i], (DWORD) kPage, nullptr, &ov[i])) continue;
                        if (GetLastError() == ERROR_IO_PENDING) { busy[i] = true; return; }
                    }
                };
                for (int i = 0; i < D; ++i) issue(i);
                for (;;) {
                    HANDLE w[D];
                    int who[D], k = 0;
                    for (int i = 0; i < D; ++i)
                        if (busy[i]) w[k] = ev[i], who[k++] = i;
                    if (!k) break;
                    const DWORD r = WaitForMultipleObjects((DWORD) k, w, FALSE, INFINITE);
                    const int i = who[r - WAIT_OBJECT_0];
                    DWORD got = 0;
                    GetOverlappedResult(h, &ov[i], &got, FALSE);
                    busy[i] = false;
                    issue(i);
                }
                std::lock_guard<std::mutex> l(mu);
                ready[p] = 1, fetched_at[p] = ms(t0, Clock::now());
                cv.notify_all();
            }
            CloseHandle(h);
        }
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(layer0_ms));   // layer 0 over every pack (turn 1 of the read)
    std::vector<double> pack_ms(npacks);
    std::atomic<uint64_t> sink{0};
    for (size_t p = 0; p < npacks; ++p) {
        const auto a = Clock::now();
        if (how == "wait" || how == "read") {
            std::unique_lock<std::mutex> l(mu);
            cv.wait(l, [&] { return ready[p] != 0; });
        }
        const size_t tb = p * pack, te = std::min(tokens, tb + pack);
        std::atomic<size_t> next{tb};
        std::vector<std::thread> w;
        for (int i = 0; i < nthreads; ++i)
            w.emplace_back([&] {   // dequant_tok: a token's 16 rows, every byte
                uint64_t s = 0;
                for (size_t t; (t = next.fetch_add(8)) < te;)
                    for (size_t u = t; u < std::min(te, t + 8); ++u)
                        for (int h = 0; h < kHeads; ++h) {
                            const uint8_t* src = base + rows[u * kHeads + h];
                            for (uint64_t b = 0; b < kRow; b += 8) s += src[b];
                        }
                sink += s;
            });
        for (auto& th : w) th.join();
        pack_ms[p] = ms(a, Clock::now());
    }
    const double total = ms(t0, Clock::now());
    fetcher.join();
    std::printf("ple_cold_fetch: io %s mem %s, ", std::getenv("PLE_IO_PRIORITY") ? std::getenv("PLE_IO_PRIORITY") : "-",
                std::getenv("PLE_MEM_PRIORITY") ? std::getenv("PLE_MEM_PRIORITY") : "-");
    std::printf("%s, %zu tokens, %zu rows, %zu pages in %zu packs, layer 0 %d ms, %d readers\n", how.c_str(),
                tokens, rows.size(), all_pages, npacks, layer0_ms, nthreads);
    std::printf("  packs (ms):");
    double layer1 = 0;
    for (double v : pack_ms) std::printf(" %.0f", v), layer1 += v;
    std::printf("\n  fetched by (ms):");
    for (double v : fetched_at) std::printf(" %.0f", v);
    std::printf("\n  layer 1 (the PLE wait) %.0f ms; read start -> last row %.0f ms (%llu)\n", layer1, total,
                (unsigned long long) (sink.load() & 1));
    return 0;
}
