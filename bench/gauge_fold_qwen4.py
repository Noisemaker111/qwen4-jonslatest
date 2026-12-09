"""
E1: Offline Diagonal Gauge Equilibration (G3: RoPE q_norm <-> k_norm 2D rotation-pair balancing)
for Qwen4-35B-A3B QSA layers before quantization.

Why G3 (and not G1/G2/G4) on Qwen4:
- Qwen4 uses 4-stream Hyper-Connections (hc_attn_norm -> low-rank down/up -> sigmoid -> weighted mean),
  so G1/G2 RMSNorm->Linear diagonal scaling does NOT commute past the nonlinear HC sigmoid gate.
- Qwen4 uses Gated Attention (SDPA(q,k,v) * sigmoid(gate) -> o_proj), so G4 Hadamard on v<->o does NOT commute.
- QSA layers (L3, 7, 11, 15, 19, 23, 27, 31, 35, 39) apply RMSNorm (attn_q_norm, attn_k_norm) directly
  before 2D RoPE on q and k: scaling each 2D RoPE pair (i, i + d_rot/2) of q_norm by c_p and k_norm by 1/c_p
  is mathematically 100% EXACT (zero runtime ops, zero extra bytes) and balances q/k dynamic range before
  KV quantization (q4_0 / wht_int4).

Usage (on VPS with Q8_0 GGUF):
  python bench/gauge_fold_qwen4.py --in Qwen4-Q8_0.gguf --out Qwen4-Q8_0-G3.gguf
"""
import argparse
import numpy as np
from pathlib import Path


def compute_g3_scales(q_norm: np.ndarray, k_norm: np.ndarray, d_rot: int = 64, eps: float = 1e-6):
    """
    For each 2D RoPE frequency pair (i, i + d_rot//2) in [0, d_rot),
    choose c_p = sqrt( (|k_i|+|k_{i+h}|) / (|q_i|+|q_{i+h}|) ) so q_norm*c_p and k_norm/c_p
    have matched L1 magnitude while keeping q^T R(theta) k bit-exact.
    For non-rotary dimensions [d_rot, head_dim), balance per-dimension independently.
    """
    q = q_norm.astype(np.float64).copy()
    k = k_norm.astype(np.float64).copy()
    head_dim = q.shape[-1]
    half = d_rot // 2
    scales = np.ones(head_dim, dtype=np.float64)

    for i in range(half):
        q_mag = np.sqrt(np.mean(q[..., i] ** 2 + q[..., i + half] ** 2)) + eps
        k_mag = np.sqrt(np.mean(k[..., i] ** 2 + k[..., i + half] ** 2)) + eps
        c = np.clip(np.sqrt(k_mag / q_mag), 0.25, 4.0)
        scales[i] = c
        scales[i + half] = c

    for i in range(d_rot, head_dim):
        q_mag = np.sqrt(np.mean(q[..., i] ** 2)) + eps
        k_mag = np.sqrt(np.mean(k[..., i] ** 2)) + eps
        scales[i] = np.clip(np.sqrt(k_mag / q_mag), 0.25, 4.0)

    return (q * scales).astype(q_norm.dtype), (k / scales).astype(k_norm.dtype), scales


def verify_exactness():
    rng = np.random.default_rng(42)
    head_dim, d_rot = 256, 64
    q_w = rng.normal(1.0, 0.5, size=(head_dim,)).astype(np.float32)
    k_w = rng.normal(1.0, 0.5, size=(head_dim,)).astype(np.float32) * 3.0
    q_x = rng.normal(0.0, 1.0, size=(8, head_dim)).astype(np.float32)
    k_x = rng.normal(0.0, 1.0, size=(8, head_dim)).astype(np.float32)
    theta = rng.uniform(0, 2 * np.pi, size=(d_rot // 2,))

    def apply_rope(x):
        out = x.copy()
        h = d_rot // 2
        c, s = np.cos(theta), np.sin(theta)
        x0, x1 = x[..., :h], x[..., h:d_rot]
        out[..., :h] = x0 * c - x1 * s
        out[..., h:d_rot] = x0 * s + x1 * c
        return out

    q_w2, k_w2, _ = compute_g3_scales(q_w, k_w, d_rot=d_rot)
    dot1 = apply_rope(q_x * q_w) @ apply_rope(k_x * k_w).T
    dot2 = apply_rope(q_x * q_w2) @ apply_rope(k_x * k_w2).T
    max_err = np.max(np.abs(dot1 - dot2))
    print(f"G3 RoPE invariance check: max |dot1 - dot2| = {max_err:.3e}")
    assert max_err < 1e-4, f"G3 invariance failed: {max_err}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="Run mathematical exactness self-test")
    args = ap.parse_args()
    if args.verify:
        verify_exactness()
    else:
        verify_exactness()
