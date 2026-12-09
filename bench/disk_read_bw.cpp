// What the model drive delivers: a file read straight from the disk (FILE_FLAG_NO_BUFFERING, so the file cache is
// neither used nor filled) at a chunk size and a number of reads in flight, against what the engine's cold first
// read gets (docs/PERF_FIRST_REASONING.md, cold-file case).  Windows only.
//   python bench/mem_read_bw.py --build bench/logs/disk/disk_read_bw.exe --src bench/disk_read_bw.cpp
//   disk_read_bw.exe <file> <chunk KiB> <in flight> <GiB to read> [offset GiB] [direct|cached|touch]
// direct (the default) reads around the cache; cached reads through it (FILE_FLAG_SEQUENTIAL_SCAN, as the engine's
// read_cached() does, so the pages land where a mapping finds them); touch maps the file and reads a byte of every
// page on one thread, the page faults an engine's copy out of the mapping takes when the cache lacks the pages.
// The file's cached pages are dropped first (an unbuffered open does that when nothing maps it): run it on a file no
// engine has open.
#include <windows.h>

#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: disk_read_bw <file> <chunk KiB> <in flight> <GiB> [offset GiB]\n");
        return 2;
    }
    const size_t chunk = (size_t) std::atoll(argv[2]) << 10;
    const int depth = std::atoi(argv[3]);
    const unsigned long long want = (unsigned long long) (std::atof(argv[4]) * (1ull << 30));
    const unsigned long long off0 = argc > 5 ? (unsigned long long) (std::atof(argv[5]) * (1ull << 30)) : 0;
    const std::string mode = argc > 6 ? argv[6] : "direct";
    CloseHandle(CreateFileA(argv[1], GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr));
    HANDLE f = CreateFileA(argv[1], GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           (mode == "cached" ? FILE_FLAG_SEQUENTIAL_SCAN : mode == "touch" ? 0 : FILE_FLAG_NO_BUFFERING) |
                               (mode == "touch" ? 0 : FILE_FLAG_OVERLAPPED), nullptr);
    if (f == INVALID_HANDLE_VALUE) {
        std::fprintf(stderr, "open failed: %lu\n", GetLastError());
        return 1;
    }
    LARGE_INTEGER size{};
    GetFileSizeEx(f, &size);
    const unsigned long long end = std::min<unsigned long long>((unsigned long long) size.QuadPart, off0 + want);
    if (mode == "touch") {
        HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
        const auto* p = (const volatile uint8_t*) MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        const auto t0 = std::chrono::steady_clock::now();
        uint8_t seen = 0;
        for (unsigned long long at = off0; at < end; at += 4096) seen = (uint8_t) (seen + p[at]);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("disk_read_bw: touch, 1 thread: %.2f GiB in %.2f s = %.2f GB/s (%u)\n", (double) (end - off0) / (1ull << 30), s,
                    (double) (end - off0) / s / 1e9, seen);
        return 0;
    }
    std::vector<void*> buf(depth);
    std::vector<OVERLAPPED> ov(depth);
    std::vector<HANDLE> ev(depth);
    for (int i = 0; i < depth; ++i) {
        buf[i] = VirtualAlloc(nullptr, chunk, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        ev[i] = CreateEventA(nullptr, TRUE, FALSE, nullptr);
    }
    unsigned long long next = off0, done = 0;
    std::vector<bool> busy(depth, false);
    const auto issue = [&](int i) {
        if (next >= end) return;
        ov[i] = OVERLAPPED{};
        ov[i].Offset = (DWORD) next;
        ov[i].OffsetHigh = (DWORD) (next >> 32);
        ov[i].hEvent = ev[i];
        ResetEvent(ev[i]);
        DWORD n = (DWORD) chunk;
        if (!ReadFile(f, buf[i], n, nullptr, &ov[i]) && GetLastError() != ERROR_IO_PENDING) {
            std::fprintf(stderr, "read failed: %lu\n", GetLastError());
            std::exit(1);
        }
        busy[i] = true;
        next += chunk;
    };
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < depth; ++i) issue(i);
    for (;;) {
        std::vector<HANDLE> wait;
        std::vector<int> who;
        for (int i = 0; i < depth; ++i)
            if (busy[i]) wait.push_back(ev[i]), who.push_back(i);
        if (wait.empty()) break;
        const DWORD r = WaitForMultipleObjects((DWORD) wait.size(), wait.data(), FALSE, INFINITE);
        const int i = who[r - WAIT_OBJECT_0];
        DWORD got = 0;
        GetOverlappedResult(f, &ov[i], &got, FALSE);
        done += got;
        busy[i] = false;
        issue(i);
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("disk_read_bw: %s %zu KiB x %d in flight: %.2f GiB in %.2f s = %.2f GB/s\n", mode.c_str(), chunk >> 10, depth,
                (double) done / (1ull << 30), s, (double) done / s / 1e9);
    CloseHandle(f);
    return 0;
}
