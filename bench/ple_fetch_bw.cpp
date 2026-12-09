// How fast this PC's drive brings in Qwen4's PLE rows (random 4 KiB pages of the 21.8 GB per-layer-embedding table)
// by each way of asking, so the engine's PleFetcher can ask the fastest way: PrefetchVirtualMemory on the mapping
// (what it does now, then 12 threads read the rows as prepare_ple() does), or N overlapped 4 KiB ReadFile requests
// through the file cache (FILE_FLAG_RANDOM_ACCESS: no read-ahead), after which the mapping finds the pages.
// Fresh random pages every run: the table is one file hard-linked into every model (the live one too), so it cannot
// be dropped from the cache, and a 21.8 GB table's random pages are cold all the same.
//   python bench/mem_read_bw.py --build bench/logs/disk/ple_fetch_bw.exe --src bench/ple_fetch_bw.cpp
//   ple_fetch_bw.exe <PLE shard> <pages, e.g. 94600> <prefetch|read|direct> [in flight: 64]
// direct: unbuffered (past the cache, into the engine's own memory; its rows would then be read from there).
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const int n = std::atoi(argv[2]);
    const std::string how = argv[3];
    const int depth = argc > 4 ? std::atoi(argv[4]) : 64;
    HANDLE f = CreateFileA(argv[1], GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    LARGE_INTEGER sz{};
    GetFileSizeEx(f, &sz);
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    const auto* base = (const volatile uint8_t*) MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    uint64_t x = 88172645463325252ull ^ (uint64_t) Clock::now().time_since_epoch().count();
    std::vector<uint64_t> at((size_t) n);
    for (auto& a : at) x ^= x << 13, x ^= x >> 7, x ^= x << 17, a = (x % ((uint64_t) sz.QuadPart / 4096)) * 4096;
    std::sort(at.begin(), at.end());   // ple_pages() sorts them too
    at.erase(std::unique(at.begin(), at.end()), at.end());
    const auto t0 = Clock::now();
    if (how == "prefetch") {
        std::vector<WIN32_MEMORY_RANGE_ENTRY> e(at.size());
        for (size_t i = 0; i < at.size(); ++i) e[i] = {(void*) (base + at[i]), 4096};
        for (size_t i = 0; i < e.size(); i += 8192)
            PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) std::min<size_t>(8192, e.size() - i), e.data() + i, 0);
    } else {
        HANDLE h = CreateFileA(argv[1], GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               (how == "direct" ? FILE_FLAG_NO_BUFFERING : FILE_FLAG_RANDOM_ACCESS) | FILE_FLAG_OVERLAPPED, nullptr);
        std::vector<OVERLAPPED> ov((size_t) depth);
        std::vector<HANDLE> ev((size_t) depth);
        std::vector<uint8_t*> buf((size_t) depth);   // page-aligned, as an unbuffered read needs
        for (auto& b : buf) b = (uint8_t*) VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        std::vector<bool> busy((size_t) depth, false);
        for (auto& e : ev) e = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        size_t next = 0;
        auto issue = [&](size_t i) {
            while (next < at.size()) {
                ov[i] = OVERLAPPED{};
                ov[i].Offset = (DWORD) at[next];
                ov[i].OffsetHigh = (DWORD) (at[next] >> 32);
                ov[i].hEvent = ev[i];
                ResetEvent(ev[i]);
                ++next;
                if (ReadFile(h, buf[i], 4096, nullptr, &ov[i])) continue;   // already cached: done at once
                if (GetLastError() == ERROR_IO_PENDING) { busy[i] = true; return; }
            }
        };
        for (size_t i = 0; i < (size_t) depth; ++i) issue(i);
        for (;;) {
            std::vector<HANDLE> w;
            std::vector<size_t> who;
            for (size_t i = 0; i < (size_t) depth && w.size() < MAXIMUM_WAIT_OBJECTS; ++i)
                if (busy[i]) w.push_back(ev[i]), who.push_back(i);
            if (w.empty()) break;
            const DWORD r = WaitForMultipleObjects((DWORD) w.size(), w.data(), FALSE, INFINITE);
            const size_t i = who[r - WAIT_OBJECT_0];
            DWORD got = 0;
            GetOverlappedResult(h, &ov[i], &got, FALSE);
            busy[i] = false;
            issue(i);
        }
    }
    const auto t1 = Clock::now();
    std::atomic<size_t> k{0};   // then the rows read out of the mapping by 12 threads, as prepare_ple() does
    std::vector<std::thread> w;
    for (int t = 0; t < 12; ++t)
        w.emplace_back([&] {
            uint8_t seen = 0;
            for (size_t i; (i = k.fetch_add(64)) < at.size();)
                for (size_t j = i; j < std::min(at.size(), i + 64); ++j) seen = (uint8_t) (seen + base[at[j]]);
        });
    for (auto& th : w) th.join();
    const auto t2 = Clock::now();
    const double a = std::chrono::duration<double, std::milli>(t1 - t0).count(), b = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::printf("ple_fetch_bw: %zu pages, %s%s: asked in %.0f ms, rows read %.0f ms after: %.0f ms in all (%.0fK pages/s)\n", at.size(),
                how.c_str(), how != "prefetch" ? (" x" + std::to_string(depth)).c_str() : "", a, b, a + b, at.size() / (a + b));
    return 0;
}
