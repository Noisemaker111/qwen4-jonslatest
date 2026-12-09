// What the RAM gives N threads reading a buffer larger than the caches (the CPU routed experts' ceiling), to set
// moe_uses_bench's GB/s against.  g++ -O2 -mavx2 -pthread bench/mem_read_bw.cpp -o mem_read_bw && ./mem_read_bw 12 1024
// On Windows `python bench/mem_read_bw.py` builds it with the repo's MSVC and runs it (poly_bench --chats does that too).
// `mem_read_bw hog <GB/s> <threads> <MiB> <seconds>` instead reads RAM at a steady rate for that long and prints what it
// took each second: it takes known bandwidth away from an engine beside it (bench/ram_slope.ts, the tok/s-vs-GB/s slope).
#include <immintrin.h>
#ifdef _WIN32
#include <malloc.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static uint8_t* alloc_filled(size_t bytes) {
#ifdef _WIN32
    auto* buf = static_cast<uint8_t*>(_aligned_malloc(bytes, 64));
#else
    auto* buf = static_cast<uint8_t*>(std::aligned_alloc(64, bytes));
#endif
    std::memset(buf, 1, bytes);
    return buf;
}

static __m256i read_span(const uint8_t* p, size_t n, __m256i acc) {
    for (size_t i = 0; i < n; i += 32) acc = _mm256_add_epi64(acc, _mm256_load_si256((const __m256i*) (p + i)));
    return acc;
}

// Each thread reads 256 KiB pieces of its own share and sleeps whenever it is ahead of rate/threads: a steady draw,
// not bursts, so the engine beside it sees a lower ceiling rather than stalls.
static int hog(double gbs, int threads, size_t mib, double seconds) {
    const size_t bytes = mib << 20, per = bytes / (size_t) threads / 32 * 32, piece = std::min<size_t>(256 << 10, per);
    uint8_t* buf = alloc_filled(bytes);
    std::atomic<long long> done{0};
    std::atomic<bool> stop{false};
    std::vector<long long> sink((size_t) threads * 8);
    const auto t0 = std::chrono::steady_clock::now();
    const double rate = gbs * 1e9 / threads;  // bytes a second each thread
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
            const uint8_t* base = buf + (size_t) t * per;
            __m256i acc = _mm256_setzero_si256();
            size_t off = 0;
            double mine = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (mine > rate * el) {
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                    continue;
                }
                if (off + piece > per) off = 0;
                acc = read_span(base + off, piece, acc);
                off += piece;
                mine += (double) piece;
                done.fetch_add((long long) piece, std::memory_order_relaxed);
            }
            sink[(size_t) t * 8] = _mm256_extract_epi64(acc, 0);
        });
    long long last = 0;
    for (int s = 1; s <= (int) seconds; ++s) {
        std::this_thread::sleep_until(t0 + std::chrono::seconds(s));
        const long long now = done.load();
        std::printf("mem_read_bw hog: second %d: %.2f GB/s\n", s, (double) (now - last) / 1e9);
        std::fflush(stdout);
        last = now;
    }
    stop = true;
    for (auto& th : pool) th.join();
    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("mem_read_bw hog: %.2f GB/s mean over %.1f s (asked %.2f)\n", (double) done.load() / el / 1e9, el, gbs);
    return sink[0] == 42 ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "hog") == 0)
        return hog(argc > 2 ? std::atof(argv[2]) : 5.0, argc > 3 ? std::atoi(argv[3]) : 2,
                   argc > 4 ? (size_t) std::atoll(argv[4]) : 1024, argc > 5 ? std::atof(argv[5]) : 60.0);
    const int threads = argc > 1 ? std::atoi(argv[1]) : 12;
    const size_t mib = argc > 2 ? (size_t) std::atoll(argv[2]) : 1024;
    const size_t bytes = mib << 20, per = bytes / (size_t) threads / 32 * 32;
    uint8_t* buf = alloc_filled(bytes);
    std::vector<long long> sink((size_t) threads * 8);
    double best = 0;
    for (int rep = 0; rep < 5; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t)
            pool.emplace_back([&, t] {
                sink[(size_t) t * 8] = _mm256_extract_epi64(read_span(buf + (size_t) t * per, per, _mm256_setzero_si256()), 0);
            });
        for (auto& th : pool) th.join();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        best = std::max(best, (double) per * threads / s / 1e9);
    }
    std::printf("mem_read_bw: %d threads, %zu MiB: %.1f GB/s (best of 5)\n", threads, mib, best);
    return sink[0] == 42 ? 1 : 0;
}
