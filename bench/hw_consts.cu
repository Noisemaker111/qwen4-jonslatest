// The GPU constants tools/hw_predict.py turns engine counters into time with, measured on this card (not datasheet):
// eager launch cost, launch + sync round trip, event-sync and query cost, graph replay cost per graph and per node,
// pinned / pageable PCIe bandwidth each way, small-copy latency, VRAM read bandwidth, device copy, mapped-host
// (zero-copy) read bandwidth, and int8 tensor-core / dp4a / fp32 FMA throughput.
// Built and run by `python bench/hw_consts.py` (nvcc; MSVC host compiler on Windows).  Prints one JSON object.
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x)                                                                                     \
    do {                                                                                          \
        cudaError_t e_ = (x);                                                                     \
        if (e_ != cudaSuccess) {                                                                  \
            std::fprintf(stderr, "hw_consts: %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__); \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

__global__ void empty_kernel() {}

__global__ void read_kernel(const int4* __restrict__ p, size_t n, unsigned long long* out) {
    int4 acc = make_int4(0, 0, 0, 0);
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const int4 v = __ldcs(p + i);
        acc.x ^= v.x, acc.y ^= v.y, acc.z ^= v.z, acc.w ^= v.w;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x7fffffff) atomicAdd(out, 1ull);
}

__global__ void fma_kernel(float* out, int iters) {
    float a = threadIdx.x * 1e-3f, b = 1.0001f, c = 0.9999f, d = blockIdx.x * 1e-4f;
    float e = a + 1, f = d + 1, g = a + 2, h = d + 2;
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            a = fmaf(a, b, c), d = fmaf(d, b, c), e = fmaf(e, b, c), f = fmaf(f, b, c);
            g = fmaf(g, b, c), h = fmaf(h, b, c);
        }
    }
    if (a + d + e + f + g + h == 1234.5f) out[0] = a;
}

__global__ void dp4a_kernel(int* out, int iters) {
    int a = threadIdx.x, b = 0x01020304, d = blockIdx.x, e = a + 1, f = d + 1, g = a + 2, h = d + 2, c = 0;
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            a = __dp4a(a, b, c), d = __dp4a(d, b, c), e = __dp4a(e, b, c), f = __dp4a(f, b, c);
            g = __dp4a(g, b, c), h = __dp4a(h, b, c);
        }
    }
    if (a + d + e + f + g + h == 1234567) out[0] = a;
}

// int8 m16n8k32 mma, the instruction the engine's int8 prompt tiles and dense TC decode use (i8_mma.cuh)
__global__ void imma_kernel(int* out, int iters) {
#if __CUDA_ARCH__ >= 800
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0, d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    const int a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, b0 = blockIdx.x, b1 = b0 + 1;
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    if (c0 + c1 + c2 + c3 + d0 + d1 + d2 + d3 == 1234567) out[0] = c0;
#else
    if (iters < 0) out[0] = 0;
#endif
}

// fp16 m16n8k16 mma with fp32 accumulate (cuBLAS fp16 GEMM path, attention)
__global__ void hmma_kernel(float* out, int iters) {
#if __CUDA_ARCH__ >= 800
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0, d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    const unsigned a0 = threadIdx.x, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, b0 = blockIdx.x, b1 = b0 + 1;
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    if (c0 + c1 + c2 + c3 + d0 + d1 + d2 + d3 == 1234.5f) out[0] = c0;
#else
    if (iters < 0) out[0] = 0;
#endif
}

static double time_kernel(void (*launch)(cudaStream_t), cudaStream_t s) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    launch(s);   // warm
    CK(cudaStreamSynchronize(s));
    double best = 1e30;
    for (int r = 0; r < 5; ++r) {
        CK(cudaEventRecord(a, s));
        launch(s);
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, a, b));
        best = std::min(best, (double) ms * 1e-3);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return best;
}

static int g_sms = 0;
static int* g_iout = nullptr;
static float* g_fout = nullptr;
static constexpr int kIters = 4096;

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    g_sms = prop.multiProcessorCount;
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CK(cudaMalloc(&g_iout, 64));
    CK(cudaMalloc(&g_fout, 64));
    empty_kernel<<<1, 32, 0, s>>>();
    CK(cudaStreamSynchronize(s));

    // 1. eager launch: host cost per back-to-back launch (the queue never fills at 20k)
    const int n_launch = 20000;
    double t_launch = 1e30;
    for (int r = 0; r < 5; ++r) {
        CK(cudaStreamSynchronize(s));
        const auto t0 = Clock::now();
        for (int i = 0; i < n_launch; ++i) empty_kernel<<<1, 32, 0, s>>>();
        t_launch = std::min(t_launch, secs(t0) / n_launch);
        CK(cudaStreamSynchronize(s));
    }
    // GPU-side: back-to-back empty kernels per second, timed on the device
    double t_launch_gpu = 1e30;
    {
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        for (int r = 0; r < 3; ++r) {
            CK(cudaEventRecord(a, s));
            for (int i = 0; i < n_launch; ++i) empty_kernel<<<1, 32, 0, s>>>();
            CK(cudaEventRecord(b, s));
            CK(cudaEventSynchronize(b));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, a, b));
            t_launch_gpu = std::min(t_launch_gpu, ms * 1e-3 / n_launch);
        }
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }

    // 2. launch + stream sync round trip (the per-layer router wait's floor), and event record + event sync
    const int n_rt = 2000;
    double t_sync = 1e30, t_event_sync = 1e30, t_query = 1e30;
    cudaEvent_t ev;
    CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    for (int r = 0; r < 3; ++r) {
        auto t0 = Clock::now();
        for (int i = 0; i < n_rt; ++i) {
            empty_kernel<<<1, 32, 0, s>>>();
            CK(cudaStreamSynchronize(s));
        }
        t_sync = std::min(t_sync, secs(t0) / n_rt);
        t0 = Clock::now();
        for (int i = 0; i < n_rt; ++i) {
            empty_kernel<<<1, 32, 0, s>>>();
            CK(cudaEventRecord(ev, s));
            CK(cudaEventSynchronize(ev));
        }
        t_event_sync = std::min(t_event_sync, secs(t0) / n_rt);
        t0 = Clock::now();
        for (int i = 0; i < n_rt * 5; ++i) (void) cudaEventQuery(ev);
        t_query = std::min(t_query, secs(t0) / (n_rt * 5));
    }

    // 3. graph replay: a graph of K empty kernels, host cost per replay and device time per node
    double t_graph_host[3] = {0, 0, 0}, t_graph_dev[3] = {0, 0, 0};
    const int ks[3] = {1, 64, 512};
    for (int gi = 0; gi < 3; ++gi) {
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < ks[gi]; ++i) empty_kernel<<<1, 32, 0, s>>>();
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiateWithFlags(&ge, g, 0));
        CK(cudaGraphLaunch(ge, s));
        CK(cudaStreamSynchronize(s));
        const int reps = 500;
        double best_h = 1e30, best_d = 1e30;
        for (int r = 0; r < 3; ++r) {
            cudaEvent_t a, b;
            CK(cudaEventCreate(&a));
            CK(cudaEventCreate(&b));
            CK(cudaEventRecord(a, s));
            const auto t0 = Clock::now();
            for (int i = 0; i < reps; ++i) CK(cudaGraphLaunch(ge, s));
            best_h = std::min(best_h, secs(t0) / reps);
            CK(cudaEventRecord(b, s));
            CK(cudaEventSynchronize(b));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, a, b));
            best_d = std::min(best_d, ms * 1e-3 / reps);
            cudaEventDestroy(a);
            cudaEventDestroy(b);
        }
        t_graph_host[gi] = best_h;
        t_graph_dev[gi] = best_d;
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
    }
    // per node on the device: slope between 64 and 512 nodes; per replay: 1-node replay's host cost
    const double graph_node_dev = (t_graph_dev[2] - t_graph_dev[1]) / (ks[2] - ks[1]);
    const double graph_node_host = (t_graph_host[2] - t_graph_host[1]) / (ks[2] - ks[1]);

    // 4. PCIe: pinned and pageable, each way, 256 MiB; small-copy latency (4 KiB, synced)
    const size_t big = (size_t) 256 << 20;
    void *d_buf, *h_pin, *h_page;
    CK(cudaMalloc(&d_buf, big));
    CK(cudaMallocHost(&h_pin, big));
    h_page = std::malloc(big);
    std::memset(h_page, 1, big);
    std::memset(h_pin, 1, big);
    auto bw = [&](void* dst, const void* src, cudaMemcpyKind k) {
        double best = 0;
        for (int r = 0; r < 4; ++r) {
            CK(cudaStreamSynchronize(s));
            const auto t0 = Clock::now();
            CK(cudaMemcpyAsync(dst, src, big, k, s));
            CK(cudaStreamSynchronize(s));
            best = std::max(best, big / secs(t0) / 1e9);
        }
        return best;
    };
    const double h2d_pinned = bw(d_buf, h_pin, cudaMemcpyHostToDevice);
    const double d2h_pinned = bw(h_pin, d_buf, cudaMemcpyDeviceToHost);
    const double h2d_page = bw(d_buf, h_page, cudaMemcpyHostToDevice);
    const double d2h_page = bw(h_page, d_buf, cudaMemcpyDeviceToHost);
    double small_h2d = 1e30, small_d2h = 1e30;
    for (int r = 0; r < 3; ++r) {
        auto t0 = Clock::now();
        for (int i = 0; i < 1000; ++i) {
            CK(cudaMemcpyAsync(d_buf, h_pin, 4096, cudaMemcpyHostToDevice, s));
            CK(cudaStreamSynchronize(s));
        }
        small_h2d = std::min(small_h2d, secs(t0) / 1000);
        t0 = Clock::now();
        for (int i = 0; i < 1000; ++i) {
            CK(cudaMemcpyAsync(h_pin, d_buf, 4096, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
        }
        small_d2h = std::min(small_d2h, secs(t0) / 1000);
    }
    // async small copy issue cost (no sync): what an expert upload's call costs the host thread
    double copy_issue = 1e30;
    for (int r = 0; r < 3; ++r) {
        const auto t0 = Clock::now();
        for (int i = 0; i < 2000; ++i) CK(cudaMemcpyAsync(d_buf, h_pin, 4096, cudaMemcpyHostToDevice, s));
        copy_issue = std::min(copy_issue, secs(t0) / 2000);
        CK(cudaStreamSynchronize(s));
    }

    // 5. VRAM read bandwidth (1 GiB, or a quarter of free memory), device-to-device copy
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    const size_t vbytes = std::min<size_t>((size_t) 1 << 30, free_b / 4) / 16 * 16;
    void* v;
    CK(cudaMalloc(&v, vbytes));
    CK(cudaMemset(v, 1, vbytes));
    unsigned long long* cnt;
    CK(cudaMalloc(&cnt, 8));
    static const int4* g_v;
    static size_t g_vn;
    static unsigned long long* g_cnt;
    g_v = (const int4*) v, g_vn = vbytes / 16, g_cnt = cnt;
    const double t_read = time_kernel([](cudaStream_t st) { read_kernel<<<g_sms * 8, 512, 0, st>>>(g_v, g_vn, g_cnt); }, s);
    const double vram_read = vbytes / t_read / 1e9;
    static void *g_d0, *g_d1;
    static size_t g_half;
    g_d0 = v, g_d1 = (char*) v + vbytes / 2, g_half = vbytes / 2;
    const double t_d2d =
        time_kernel([](cudaStream_t st) { CK(cudaMemcpyAsync(g_d1, g_d0, g_half, cudaMemcpyDeviceToDevice, st)); }, s);
    const double d2d = 2.0 * g_half / t_d2d / 1e9;   // read + write

    // 6. mapped host memory read by a kernel over PCIe (BasinKV's host-pinned KV)
    void* hm;
    const size_t hbytes = (size_t) 128 << 20;
    CK(cudaHostAlloc(&hm, hbytes, cudaHostAllocMapped));
    std::memset(hm, 1, hbytes);
    void* hmd;
    CK(cudaHostGetDevicePointer(&hmd, hm, 0));
    static const int4* g_h;
    static size_t g_hn;
    g_h = (const int4*) hmd, g_hn = hbytes / 16;
    const double t_mapped = time_kernel([](cudaStream_t st) { read_kernel<<<g_sms * 4, 256, 0, st>>>(g_h, g_hn, g_cnt); }, s);
    const double mapped_read = hbytes / t_mapped / 1e9;

    // 7. compute peaks: fp32 FMA, dp4a, int8 mma, fp16 mma (all SMs, 8 warps each... enough to saturate)
    const int blocks = g_sms * 8, threads = 256;
    static int s_blocks, s_threads;
    s_blocks = blocks, s_threads = threads;
    const double t_fma = time_kernel([](cudaStream_t st) { fma_kernel<<<s_blocks, s_threads, 0, st>>>(g_fout, kIters); }, s);
    const double fma_tflops = 2.0 * 6 * 16 * (double) kIters * blocks * threads / t_fma / 1e12;
    const double t_dp4a = time_kernel([](cudaStream_t st) { dp4a_kernel<<<s_blocks, s_threads, 0, st>>>(g_iout, kIters); }, s);
    const double dp4a_tops = 8.0 * 6 * 16 * (double) kIters * blocks * threads / t_dp4a / 1e12;
    double imma_tops = 0, hmma_tflops = 0;
    if (prop.major >= 8) {
        const int it = kIters / 4;
        static int s_it;
        s_it = it;
        const double t_i = time_kernel([](cudaStream_t st) { imma_kernel<<<s_blocks, s_threads, 0, st>>>(g_iout, s_it); }, s);
        // a warp's m16n8k32 = 2*16*8*32 ops; 16 per inner loop
        imma_tops = 2.0 * 16 * 8 * 32 * 16 * (double) it * blocks * (threads / 32) / t_i / 1e12;
        const double t_h = time_kernel([](cudaStream_t st) { hmma_kernel<<<s_blocks, s_threads, 0, st>>>(g_fout, s_it); }, s);
        hmma_tflops = 2.0 * 16 * 8 * 16 * 16 * (double) it * blocks * (threads / 32) / t_h / 1e12;
    }
    CK(cudaDeviceSynchronize());

    std::printf(
        "{\"gpu\": \"%s\", \"sm\": \"%d.%d\", \"sms\": %d, \"vram_total_gib\": %.2f, \"vram_free_gib\": %.2f,\n"
        " \"launch_host_us\": %.3f, \"launch_gpu_us\": %.3f, \"sync_roundtrip_us\": %.2f, \"event_sync_roundtrip_us\": %.2f,"
        " \"event_query_us\": %.3f,\n"
        " \"graph_replay_host_us\": %.3f, \"graph_replay_dev_us_1\": %.3f, \"graph_node_dev_us\": %.4f, \"graph_node_host_us\": %.5f,"
        " \"graph_replay_host_us_512\": %.3f,\n"
        " \"h2d_pinned_gbs\": %.2f, \"d2h_pinned_gbs\": %.2f, \"h2d_pageable_gbs\": %.2f, \"d2h_pageable_gbs\": %.2f,"
        " \"small_h2d_sync_us\": %.2f, \"small_d2h_sync_us\": %.2f, \"copy_issue_us\": %.3f,\n"
        " \"vram_read_gbs\": %.1f, \"d2d_copy_gbs\": %.1f, \"mapped_host_read_gbs\": %.2f,\n"
        " \"fp32_fma_tflops\": %.2f, \"dp4a_tops\": %.2f, \"int8_mma_tops\": %.2f, \"fp16_mma_tflops\": %.2f}\n",
        prop.name, prop.major, prop.minor, prop.multiProcessorCount, total_b / 1073741824.0, free_b / 1073741824.0,
        t_launch * 1e6, t_launch_gpu * 1e6, t_sync * 1e6, t_event_sync * 1e6, t_query * 1e6, t_graph_host[0] * 1e6,
        t_graph_dev[0] * 1e6, graph_node_dev * 1e6, graph_node_host * 1e6, t_graph_host[2] * 1e6, h2d_pinned, d2h_pinned,
        h2d_page, d2h_page, small_h2d * 1e6, small_d2h * 1e6, copy_issue * 1e6, vram_read, d2d, mapped_read, fma_tflops,
        dp4a_tops, imma_tops, hmma_tflops);
    return 0;
}
