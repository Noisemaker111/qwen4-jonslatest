// Costs the load pays, each alone: CUDA init, pinned alloc, pinned H2D bandwidth, and DMA straight from a registered
// (page-locked) view of the mapped model file instead of a CPU copy into a staging buffer.
// Usage: regprobe <file> <off_mib> <len_mib>
#define NOMINMAX
#include <windows.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static double ms(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e)); } } while (0)

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const size_t off = (size_t) _atoi64(argv[2]) << 20, len = (size_t) _atoi64(argv[3]) << 20;
    auto t = std::chrono::steady_clock::now();
    CK(cudaFree(nullptr));
    std::printf("cuda init %.1f ms\n", ms(t));
    void* d = nullptr;
    t = std::chrono::steady_clock::now();
    CK(cudaMalloc(&d, len));
    std::printf("cudaMalloc %zu MiB %.1f ms\n", len >> 20, ms(t));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    void* h = nullptr;
    t = std::chrono::steady_clock::now();
    CK(cudaHostAlloc(&h, size_t(256) << 20, cudaHostAllocDefault));
    std::printf("cudaHostAlloc 256 MiB %.1f ms\n", ms(t));
    std::memset(h, 1, size_t(256) << 20);
    for (int i = 0; i < 2; ++i) {
        t = std::chrono::steady_clock::now();
        for (int k = 0; k < 4; ++k) CK(cudaMemcpyAsync(d, h, size_t(256) << 20, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
        std::printf("pinned H2D 1 GiB %.1f ms = %.2f GB/s\n", ms(t), 1.073741824 / ms(t) * 1e3);
    }

    HANDLE f = CreateFileA(argv[1], GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    const uint8_t* base = (const uint8_t*) MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    // a page-aligned span inside the view
    const uint8_t* p = base + off;
    t = std::chrono::steady_clock::now();
    cudaError_t e = cudaHostRegister((void*) p, len, cudaHostRegisterReadOnly);
    std::printf("cudaHostRegister(ReadOnly) of mapped file %zu MiB: %s %.1f ms\n", len >> 20, cudaGetErrorString(e), ms(t));
    if (e != cudaSuccess) {
        cudaGetLastError();
        t = std::chrono::steady_clock::now();
        e = cudaHostRegister((void*) p, len, cudaHostRegisterDefault);
        std::printf("cudaHostRegister(Default) of mapped file: %s %.1f ms\n", cudaGetErrorString(e), ms(t));
    }
    if (e == cudaSuccess) {
        t = std::chrono::steady_clock::now();
        CK(cudaMemcpyAsync(d, p, len, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
        std::printf("H2D from registered file view %.1f ms = %.2f GB/s\n", ms(t), len / ms(t) / 1e6);
        t = std::chrono::steady_clock::now();
        CK(cudaHostUnregister((void*) p));
        std::printf("unregister %.1f ms\n", ms(t));
    } else {
        cudaGetLastError();
    }
    // VirtualLock of the same span as a page-in primitive (needs the working set raised)
    SIZE_T mn, mx;
    GetProcessWorkingSetSize(GetCurrentProcess(), &mn, &mx);
    SetProcessWorkingSetSize(GetCurrentProcess(), len + (size_t(512) << 20), len + (size_t(1) << 30));
    const uint8_t* q = base + off + len;   // the next span, not yet touched by this process
    t = std::chrono::steady_clock::now();
    BOOL ok = VirtualLock((void*) q, len);
    std::printf("VirtualLock next %zu MiB: %d (err %lu) %.1f ms\n", len >> 20, ok, ok ? 0 : GetLastError(), ms(t));
    if (ok) {
        t = std::chrono::steady_clock::now();
        CK(cudaMemcpyAsync(d, q, len, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
        std::printf("H2D pageable-but-resident %.1f ms = %.2f GB/s\n", ms(t), len / ms(t) / 1e6);
        VirtualUnlock((void*) q, len);
    }
    return 0;
}
