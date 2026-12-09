#define NOMINMAX
// How fast can bytes of a cached model file reach this process?  mapped (page faults) vs buffered ReadFile vs
// unbuffered overlapped ReadFile, with N threads, over [off, off+len).  Usage: readprobe <file> <off_mib> <len_mib> <threads> <mode>
// mode: map | read | direct
#include <windows.h>
#include <atomic>
#include <algorithm>
#include <string>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 6) return 2;
    const char* path = argv[1];
    const size_t off = (size_t) _atoi64(argv[2]) << 20, len = (size_t) _atoi64(argv[3]) << 20;
    const int nt = std::atoi(argv[4]);
    const std::string mode = argv[5];
    const size_t piece = size_t(4) << 20;
    std::vector<uint8_t*> bufs(nt);
    for (auto& b : bufs) {
        b = (uint8_t*) VirtualAlloc(nullptr, piece, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        std::memset(b, 1, piece);
    }
    std::atomic<size_t> next{0};
    auto t0 = std::chrono::steady_clock::now();
    if (mode == "map") {
        HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
        const uint8_t* base = (const uint8_t*) MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> th;
        for (int t = 0; t < nt; ++t)
            th.emplace_back([&, t] {
                for (;;) {
                    const size_t at = next.fetch_add(piece);
                    if (at >= len) break;
                    std::memcpy(bufs[t], base + off + at, std::min(piece, len - at));
                }
            });
        for (auto& x : th) x.join();
    } else {
        const bool direct = mode == "direct";
        std::vector<std::thread> th;
        for (int t = 0; t < nt; ++t)
            th.emplace_back([&, t] {
                HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                       direct ? FILE_FLAG_NO_BUFFERING : 0, nullptr);
                for (;;) {
                    const size_t at = next.fetch_add(piece);
                    if (at >= len) break;
                    OVERLAPPED o{};
                    o.Offset = (DWORD) (off + at);
                    o.OffsetHigh = (DWORD) ((off + at) >> 32);
                    DWORD got = 0;
                    if (!ReadFile(f, bufs[t], (DWORD) std::min(piece, len - at), &got, &o)) {
                        std::printf("read failed %lu\n", GetLastError());
                        break;
                    }
                }
                CloseHandle(f);
            });
        for (auto& x : th) x.join();
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%s threads=%d %.0f MiB in %.1f ms = %.2f GB/s\n", mode.c_str(), nt, len / 1048576.0, s * 1e3,
                len / s / 1e9);
}
