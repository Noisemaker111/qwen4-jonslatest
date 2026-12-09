// bench/trellis_ablate_core.cpp - Fast exact quantization & Hadamard ablation core.
// Links against llama.cpp's libggml-base.so for exact IQ4_XS / Q4_K / Q5_K / Q6_K / IQ4_NL
// and implements exact PolyStrata Viterbi trellis encoders for TQ2_T (144), TQK6 (145),
// TQK7 (146), TQP5 (147), TQP6 (148), TQP7 (149), plus experimental TQP8 (K=8, 4.125 bpw).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "ggml.h"
#include "ggml-common-tq.h"

namespace {

inline float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu, man = h & 0x3ffu, bits;
    if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | (man << 13);
    } else if (exp != 0) {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    } else if (man == 0) {
        bits = sign;
    } else {
        const float m = (float)man * (1.0f / 16777216.0f);
        return sign ? -m : m;
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man = (man | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((man + 0x1000u) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    uint32_t r = sign | ((uint32_t)exp << 10) | ((man + 0x1000u) >> 13);
    return (uint16_t)r;
}

struct TqTables {
    float lut_x[2048];
    float lut_y[2048];
    uint16_t state_pa[32768];
    uint16_t state_pb[32768];
    float lut_rms;
    bool init = false;

    void ensure() {
        if (init) return;
        double s2 = 0.0;
        for (int i = 0; i < 2048; ++i) {
            lut_x[i] = h2f(tq_lut_f16[2 * i + 0]);
            lut_y[i] = h2f(tq_lut_f16[2 * i + 1]);
            s2 += (double)lut_x[i] * lut_x[i] + (double)lut_y[i] * lut_y[i];
        }
        lut_rms = (float)std::sqrt(s2 / 4096.0);
        for (uint32_t s = 0; s < 32768u; ++s) {
            const uint32_t x = s * 0x9e3779b1u;
            state_pa[s] = (uint16_t)(x >> 21);
            state_pb[s] = (uint16_t)((x >> 10) & 2047u);
        }
        init = true;
    }
};

TqTables g_tq;

inline void write_bits_lsb(uint8_t* qs, int bit_off, int k, uint32_t val) {
    for (int i = 0; i < k; ++i) {
        if ((val >> i) & 1u) {
            const int b = bit_off + i;
            qs[b >> 3] |= (uint8_t)(1u << (b & 7));
        }
    }
}

inline uint32_t read_state_circular(const uint8_t* qs, int nb, int off) {
    const int i0 = off >> 3;
    const int i1 = (i0 + 1) % nb;
    const int i2 = (i0 + 2) % nb;
    const uint32_t w = (uint32_t)qs[i0] | ((uint32_t)qs[i1] << 8) | ((uint32_t)qs[i2] << 16);
    return (w >> (off & 7)) & 0x7fffu;
}

// Decode a single 128-weight block of pair trellis (K=5,6,7,8; V=2) or quad trellis (K=6,7,8; V=4).
void decode_trellis_block(const uint8_t* blk, int K, int V, float* out) {
    g_tq.ensure();
    uint16_t d16;
    std::memcpy(&d16, blk, 2);
    const float d = h2f(d16);
    const uint8_t* qs = blk + 2;
    if (V == 2) {
        const int nb = 8 * K;
        for (int t = 0; t < 64; ++t) {
            const int off = (63 - t) * K;
            const uint32_t s = read_state_circular(qs, nb, off);
            const uint16_t pa = g_tq.state_pa[s];
            out[2 * t + 0] = d * g_tq.lut_x[pa];
            out[2 * t + 1] = d * g_tq.lut_y[pa];
        }
    } else {
        const int nb = 4 * K;
        for (int t = 0; t < 32; ++t) {
            uint32_t s;
            if (K == 8) {
                s = (((uint32_t)qs[(t + 31) & 31] << 8) | qs[t]) & 0x7fffu;
            } else {
                const int off = (31 - t) * K;
                s = read_state_circular(qs, nb, off);
            }
            const uint16_t pa = g_tq.state_pa[s];
            const uint16_t pb = g_tq.state_pb[s];
            out[4 * t + 0] = d * g_tq.lut_x[pa];
            out[4 * t + 1] = d * g_tq.lut_y[pa];
            out[4 * t + 2] = d * g_tq.lut_x[pb];
            out[4 * t + 3] = d * g_tq.lut_y[pb];
        }
    }
}

// Fast O(T * 2^15) tail-biting Viterbi encoder for one 128-weight block.
// Supports V=2 (T=64 steps, K in {5,6,7,8}) and V=4 (T=32 steps, K in {6,7,8}).
void encode_trellis_block(const float* w_in, const float* imp_in, int K, int V, int n_scale_iters, uint8_t* blk_out, float* recon_out) {
    g_tq.ensure();
    constexpr int S = 32768;
    const int T = 128 / V;
    const int suf_bits = 15 - K;
    const int n_suf = 1 << suf_bits;
    const int suf_mask = n_suf - 1;
    const int n_sym = 1 << K;
    const int n_hi = n_sym; // since suf_bits + K = 15

    // Per-thread scratch buffers (avoids repeated heap allocations under OpenMP)
    thread_local std::vector<float> dp_prev(S), dp_curr(S);
    thread_local std::vector<float> best_val(1024);
    thread_local std::vector<uint8_t> best_hi_buf(64 * 1024); // [T * n_suf]
    thread_local std::vector<float> pt_cost(2048);
    thread_local std::vector<float> pt_cost2(2048);

    // Initial RMS-based scale
    double w2 = 0.0, imp_sum = 0.0;
    for (int i = 0; i < 128; ++i) {
        const float im = imp_in ? imp_in[i] : 1.0f;
        w2 += (double)im * w_in[i] * w_in[i];
        imp_sum += (double)im;
    }
    if (w2 <= 1e-30) {
        const int nb = (T * K) / 8;
        std::memset(blk_out, 0, 2 + nb);
        if (recon_out) std::memset(recon_out, 0, 128 * sizeof(float));
        return;
    }
    float d = (float)std::sqrt(w2 / std::max(imp_sum, 1e-12)) / g_tq.lut_rms;
    uint16_t best_d16 = f2h(d);
    double best_err = std::numeric_limits<double>::infinity();
    uint8_t best_u[64] = {};

    auto run_viterbi = [&](float scale_d, uint8_t u_out[64]) -> double {
        const float inv_d = 1.0f / std::max(scale_d, 1e-12f);
        const float d2 = scale_d * scale_d;

        // Precompute step targets normalized by d
        float wn[128], imw[128];
        for (int i = 0; i < 128; ++i) {
            wn[i] = w_in[i] * inv_d;
            imw[i] = imp_in ? imp_in[i] : 1.0f;
        }

        // Helper: run one full T-step sweep given initial dp_prev, filling best_hi_buf
        auto sweep = [&]() {
            for (int t = 0; t < T; ++t) {
                // Step 1: reduce dp_prev over high K bits for each suffix a in [0, n_suf)
                uint8_t* bhi = best_hi_buf.data() + t * n_suf;
                for (int a = 0; a < n_suf; ++a) {
                    float bv = dp_prev[a];
                    uint8_t bh = 0;
                    for (int h = 1; h < n_hi; ++h) {
                        const float v = dp_prev[(h << suf_bits) | a];
                        if (v < bv) {
                            bv = v;
                            bh = (uint8_t)h;
                        }
                    }
                    best_val[a] = bv;
                    bhi[a] = bh;
                }

                // Step 2: precompute 2048 2D point costs for this step
                if (V == 2) {
                    const float w0 = wn[2 * t + 0], w1 = wn[2 * t + 1];
                    const float m0 = imw[2 * t + 0], m1 = imw[2 * t + 1];
                    for (int p = 0; p < 2048; ++p) {
                        const float e0 = g_tq.lut_x[p] - w0;
                        const float e1 = g_tq.lut_y[p] - w1;
                        pt_cost[p] = m0 * e0 * e0 + m1 * e1 * e1;
                    }
                    for (int a = 0; a < n_suf; ++a) {
                        const float base = best_val[a];
                        const int s0 = a << K;
                        const uint16_t* pa_ptr = g_tq.state_pa + s0;
                        float* dst = dp_curr.data() + s0;
                        for (int u = 0; u < n_sym; ++u) {
                            dst[u] = base + pt_cost[pa_ptr[u]];
                        }
                    }
                } else {
                    const float w0 = wn[4 * t + 0], w1 = wn[4 * t + 1];
                    const float w2 = wn[4 * t + 2], w3 = wn[4 * t + 3];
                    const float m0 = imw[4 * t + 0], m1 = imw[4 * t + 1];
                    const float m2 = imw[4 * t + 2], m3 = imw[4 * t + 3];
                    for (int p = 0; p < 2048; ++p) {
                        const float e0 = g_tq.lut_x[p] - w0;
                        const float e1 = g_tq.lut_y[p] - w1;
                        pt_cost[p] = m0 * e0 * e0 + m1 * e1 * e1;
                        const float e2 = g_tq.lut_x[p] - w2;
                        const float e3 = g_tq.lut_y[p] - w3;
                        pt_cost2[p] = m2 * e2 * e2 + m3 * e3 * e3;
                    }
                    for (int a = 0; a < n_suf; ++a) {
                        const float base = best_val[a];
                        const int s0 = a << K;
                        const uint16_t* pa_ptr = g_tq.state_pa + s0;
                        const uint16_t* pb_ptr = g_tq.state_pb + s0;
                        float* dst = dp_curr.data() + s0;
                        for (int u = 0; u < n_sym; ++u) {
                            dst[u] = base + pt_cost[pa_ptr[u]] + pt_cost2[pb_ptr[u]];
                        }
                    }
                }
                dp_prev.swap(dp_curr);
            }
        };

        // Pass 1: free start to find optimal tail-biting circular wrap suffix a0
        std::fill(dp_prev.begin(), dp_prev.end(), 0.0f);
        sweep();
        int best_end = 0;
        float best_end_v = dp_prev[0];
        for (int s = 1; s < S; ++s) {
            if (dp_prev[s] < best_end_v) {
                best_end_v = dp_prev[s];
                best_end = s;
            }
        }
        const int a0 = best_end & suf_mask;

        // Pass 2: exact tail-biting pass starting and ending at suffix a0
        const float INF = 1e30f;
        std::fill(dp_prev.begin(), dp_prev.end(), INF);
        dp_prev[a0] = 0.0f; // hi bits at t=-1 are discarded at t=0, only suffix a0 matters
        sweep();

        int s_cur = a0;
        float best_circ = INF;
        for (int h = 0; h < n_hi; ++h) {
            const int cand = (h << suf_bits) | a0;
            if (dp_prev[cand] < best_circ) {
                best_circ = dp_prev[cand];
                s_cur = cand;
            }
        }

        // Backtrack T steps
        for (int t = T - 1; t >= 0; --t) {
            u_out[t] = (uint8_t)(s_cur & (n_sym - 1));
            const int a_prev = s_cur >> K;
            const int h_prev = best_hi_buf[t * n_suf + a_prev];
            s_cur = (h_prev << suf_bits) | a_prev;
        }
        return (double)best_circ * (double)d2;
    };

    // Scale coordinate-descent refinement
    float cur_d = h2f(f2h(d));
    uint8_t u_tmp[64] = {};
    for (int it = 0; it < std::max(1, n_scale_iters); ++it) {
        if (cur_d <= 1e-12f) break;
        const double err = run_viterbi(cur_d, u_tmp);
        if (err < best_err) {
            best_err = err;
            best_d16 = f2h(cur_d);
            std::memcpy(best_u, u_tmp, T);
        }
        // Closed-form optimal scale given codes u_tmp
        // Pack temporarily to decode exact codebook points (without scale)
        uint8_t tmp_blk[128] = {};
        const uint16_t one16 = f2h(1.0f);
        std::memcpy(tmp_blk, &one16, 2);
        const int nb = (T * K) / 8;
        if (V == 4 && K == 8) {
            for (int t = 0; t < 32; ++t) tmp_blk[2 + t] = u_tmp[t];
        } else {
            for (int t = 0; t < T; ++t) write_bits_lsb(tmp_blk + 2, (T - 1 - t) * K, K, u_tmp[t]);
        }
        float q_unit[128];
        decode_trellis_block(tmp_blk, K, V, q_unit);
        double num = 0.0, den = 0.0;
        for (int i = 0; i < 128; ++i) {
            const float im = imp_in ? imp_in[i] : 1.0f;
            num += (double)im * w_in[i] * q_unit[i];
            den += (double)im * q_unit[i] * q_unit[i];
        }
        if (den <= 1e-20) break;
        const float opt_d = h2f(f2h((float)(num / den)));
        // Evaluate exact error at opt_d with current codes too
        double opt_err = 0.0;
        for (int i = 0; i < 128; ++i) {
            const float im = imp_in ? imp_in[i] : 1.0f;
            const double diff = (double)opt_d * q_unit[i] - w_in[i];
            opt_err += (double)im * diff * diff;
        }
        if (opt_err < best_err) {
            best_err = opt_err;
            best_d16 = f2h(opt_d);
            std::memcpy(best_u, u_tmp, T);
        }
        if (std::fabs(opt_d - cur_d) <= 1e-4f * std::fabs(cur_d)) break;
        cur_d = opt_d;
    }

    // Write final packed block
    const int nb = (T * K) / 8;
    std::memset(blk_out, 0, 2 + nb);
    std::memcpy(blk_out, &best_d16, 2);
    if (V == 4 && K == 8) {
        for (int t = 0; t < 32; ++t) blk_out[2 + t] = best_u[t];
    } else {
        for (int t = 0; t < T; ++t) write_bits_lsb(blk_out + 2, (T - 1 - t) * K, K, best_u[t]);
    }
    if (recon_out) {
        decode_trellis_block(blk_out, K, V, recon_out);
    }
}

} // namespace

extern "C" {

// In-place normalized block Walsh-Hadamard transform with optional sign/scale vector.
// Matches PolyStrata hadamard.cpp: x[i] *= scales[i], then H_block / sqrt(block).
void ablate_hadamard_rows(float* x, int nrows, int ncols, int block, const float* scales) {
    const float inv_s = 1.0f / std::sqrt((float)block);
#pragma omp parallel for schedule(static)
    for (int r = 0; r < nrows; ++r) {
        float* row = x + (size_t)r * ncols;
        if (scales) {
            for (int i = 0; i < ncols; ++i) row[i] *= scales[i];
        }
        for (int b0 = 0; b0 < ncols; b0 += block) {
            float* v = row + b0;
            for (int len = 1; len < block; len <<= 1) {
                for (int i = 0; i < block; i += (len << 1)) {
                    for (int j = i; j < i + len; ++j) {
                        const float a = v[j], c = v[j + len];
                        v[j] = a + c;
                        v[j + len] = a - c;
                    }
                }
            }
            for (int i = 0; i < block; ++i) v[i] *= inv_s;
        }
    }
}

// Quantize and dequantize using exact llama.cpp libggml-base.so quantizer.
// type_id: ggml_type (e.g., 23=IQ4_XS, 12=Q4_K, 20=IQ4_NL, 13=Q5_K, 14=Q6_K, 2=Q4_0).
// imatrix: optional [ncols] importance vector (nullptr for uniform).
void ablate_ggml_roundtrip(int type_id, const float* src, float* recon, int nrows, int ncols, const float* imatrix) {
    const ggml_type t = (ggml_type)type_id;
    ggml_quantize_init(t);
    const ggml_type_traits* tr = ggml_get_type_traits(t);
    const size_t row_bytes = ((size_t)ncols / (size_t)tr->blck_size) * tr->type_size;
    std::vector<uint8_t> buf((size_t)nrows * row_bytes);

#pragma omp parallel for schedule(static)
    for (int r = 0; r < nrows; ++r) {
        ggml_quantize_chunk(t, src + (size_t)r * ncols, buf.data() + (size_t)r * row_bytes, 0, 1, ncols, imatrix);
        tr->to_float(buf.data() + (size_t)r * row_bytes, recon + (size_t)r * ncols, ncols);
    }
}

// Quantize and dequantize using exact PolyStrata trellis Viterbi encoder.
// mode: 144=TQ2_T, 145=TQK6, 146=TQK7, 147=TQP5, 148=TQP6, 149=TQP7, 150=TQP8 (experimental 4.125 bpw).
void ablate_trellis_roundtrip(int mode, const float* src, float* recon, int nrows, int ncols, const float* imatrix, int n_scale_iters, uint8_t* raw_out) {
    int K = 7, V = 2;
    switch (mode) {
        case 144: K = 8; V = 4; break; // TQ2_T: 34B / 128 = 2.125 bpw
        case 145: K = 6; V = 4; break; // TQK6:  26B / 128 = 1.625 bpw
        case 146: K = 7; V = 4; break; // TQK7:  30B / 128 = 1.875 bpw
        case 147: K = 5; V = 2; break; // TQP5:  42B / 128 = 2.625 bpw
        case 148: K = 6; V = 2; break; // TQP6:  50B / 128 = 3.125 bpw
        case 149: K = 7; V = 2; break; // TQP7:  58B / 128 = 3.625 bpw
        case 150: K = 8; V = 2; break; // TQP8:  66B / 128 = 4.125 bpw (experimental)
        default: return;
    }
    const int nblk_per_row = ncols / 128;
    const size_t blk_bytes = 2 + (size_t)((128 / V) * K) / 8;
    const int total_blks = nrows * nblk_per_row;
    g_tq.ensure();

#pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < total_blks; ++b) {
        const int r = b / nblk_per_row;
        const int c0 = (b % nblk_per_row) * 128;
        uint8_t local_blk[128];
        uint8_t* dst_blk = raw_out ? (raw_out + (size_t)b * blk_bytes) : local_blk;
        encode_trellis_block(
            src + (size_t)r * ncols + c0,
            imatrix ? (imatrix + c0) : nullptr,
            K, V, n_scale_iters,
            dst_blk,
            recon ? (recon + (size_t)r * ncols + c0) : nullptr
        );
    }
}

void ablate_dequant_q8_0(const void* src, float* dst, int64_t n) {
    const ggml_type_traits* tr = ggml_get_type_traits(GGML_TYPE_Q8_0);
    tr->to_float(src, dst, n);
}

float ablate_lut_rms() {
    g_tq.ensure();
    return g_tq.lut_rms;
}

// Fast OpenMP batch converter for a full [n_exp, out_dim, in_dim] Q8_0 expert tensor -> target ggml_type.
// If had_block > 0 and d_vec != nullptr: applies W' = (W * d_vec) @ H_{had_block}^T per row before quantizing.
// imat_per_exp: optional [n_exp, in_dim] float32 importance variances.
size_t ablate_quantize_q8_experts(
    const uint8_t* src_q8,
    uint8_t* dst_quant,
    int n_exp,
    int out_dim,
    int in_dim,
    int dst_type_id,
    int had_block,
    const float* d_vec,
    const float* imat_per_exp
) {
    const ggml_type dt = (ggml_type)dst_type_id;
    ggml_quantize_init(dt);
    const ggml_type_traits* tr_q8 = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const ggml_type_traits* tr_dst = ggml_get_type_traits(dt);
    const size_t src_row_bytes = ((size_t)in_dim / (size_t)tr_q8->blck_size) * tr_q8->type_size;
    const size_t dst_row_bytes = ((size_t)in_dim / (size_t)tr_dst->blck_size) * tr_dst->type_size;
    const size_t src_exp_bytes = (size_t)out_dim * src_row_bytes;
    const size_t dst_exp_bytes = (size_t)out_dim * dst_row_bytes;
    const float inv_s = had_block > 0 ? (1.0f / std::sqrt((float)had_block)) : 1.0f;

#pragma omp parallel for schedule(dynamic, 1)
    for (int e = 0; e < n_exp; ++e) {
        std::vector<float> row_f32((size_t)in_dim);
        std::vector<float> q_imp;
        const float* imp_ptr = nullptr;
        if (imat_per_exp) {
            const float* raw_imp = imat_per_exp + (size_t)e * in_dim;
            if (had_block > 0 && d_vec) {
                q_imp.resize((size_t)in_dim);
                for (int b0 = 0; b0 < in_dim; b0 += had_block) {
                    double s = 0.0;
                    for (int i = 0; i < had_block; ++i) {
                        const double dv = (double)d_vec[b0 + i];
                        s += (double)raw_imp[b0 + i] / (dv * dv);
                    }
                    const float avg = (float)(s / (double)had_block);
                    for (int i = 0; i < had_block; ++i) q_imp[b0 + i] = avg;
                }
                imp_ptr = q_imp.data();
            } else {
                imp_ptr = raw_imp;
            }
        }
        const uint8_t* exp_src = src_q8 + (size_t)e * src_exp_bytes;
        uint8_t* exp_dst = dst_quant + (size_t)e * dst_exp_bytes;
        for (int r = 0; r < out_dim; ++r) {
            tr_q8->to_float(exp_src + (size_t)r * src_row_bytes, row_f32.data(), in_dim);
            if (had_block > 0) {
                if (d_vec) {
                    for (int i = 0; i < in_dim; ++i) row_f32[i] *= d_vec[i];
                }
                for (int b0 = 0; b0 < in_dim; b0 += had_block) {
                    float* v = row_f32.data() + b0;
                    for (int len = 1; len < had_block; len <<= 1) {
                        for (int i = 0; i < had_block; i += (len << 1)) {
                            for (int j = i; j < i + len; ++j) {
                                const float a = v[j], c = v[j + len];
                                v[j] = a + c;
                                v[j + len] = a - c;
                            }
                        }
                    }
                    for (int i = 0; i < had_block; ++i) v[i] *= inv_s;
                }
            }
            ggml_quantize_chunk(dt, row_f32.data(), exp_dst + (size_t)r * dst_row_bytes, 0, 1, in_dim, imp_ptr);
        }
    }
    return (size_t)n_exp * dst_exp_bytes;
}

// Fast column-wise RMS across all experts of a Q8_0 tensor [n_exp, out_dim, in_dim]
void ablate_q8_col_rms(const uint8_t* src_q8, int n_exp, int out_dim, int in_dim, float* col_rms_out) {
    const ggml_type_traits* tr_q8 = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const size_t src_row_bytes = ((size_t)in_dim / (size_t)tr_q8->blck_size) * tr_q8->type_size;
    const size_t src_exp_bytes = (size_t)out_dim * src_row_bytes;
    std::vector<double> sum2((size_t)in_dim, 0.0);

#pragma omp parallel
    {
        std::vector<double> local_s2((size_t)in_dim, 0.0);
        std::vector<float> row_f32((size_t)in_dim);
#pragma omp for schedule(static)
        for (int e = 0; e < n_exp; ++e) {
            const uint8_t* exp_src = src_q8 + (size_t)e * src_exp_bytes;
            for (int r = 0; r < out_dim; ++r) {
                tr_q8->to_float(exp_src + (size_t)r * src_row_bytes, row_f32.data(), in_dim);
                for (int c = 0; c < in_dim; ++c) {
                    const double v = (double)row_f32[c];
                    local_s2[c] += v * v;
                }
            }
        }
#pragma omp critical
        {
            for (int c = 0; c < in_dim; ++c) sum2[c] += local_s2[c];
        }
    }
    const double denom = std::max(1.0, (double)n_exp * (double)out_dim);
    for (int c = 0; c < in_dim; ++c) {
        col_rms_out[c] = (float)std::sqrt(sum2[c] / denom + 1e-12);
    }
}

} // extern "C"
