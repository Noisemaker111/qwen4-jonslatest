"""
Pre-folds `models/looped-qwen4/ckpt_best.safetensors` (HCWorkspaceEntry + 4 HCCrossPassMixers
at layers 15, 19, 23, 27) into a flat FP32 binary sidecar `models/looped-qwen4/loop_t2_prefolded.bin`
for zero-dependency loading in our custom `llama.cpp` (`qwen4exp.cpp`).

Format (little-endian):
  Magic: b"Q4LP" (4 bytes)
  Header (6 x int32): version=1, core_start=12, core_end=28, hc_count=4, hidden_size=2048, rank=128
  n_mixers (int32) = 4, mixer_layers (4 x int32) = [15, 19, 23, 27]
  WorkspaceEntry tensors (FP32, contiguous):
    norm_s_w [8192], norm_a_w [8192], entry_a [128, 16384], entry_b [8192, 128], gs_eff [8192], gm_eff [8192]
  For each mixer in mixer_layers (FP32, contiguous):
    norm_w [8192], mix_a [128, 8192], mix_b [8192, 128], g_eff [8192], dk_eff [8192]
"""
import argparse
import json
import struct
from pathlib import Path
import torch
from safetensors.torch import load_file


def clamp_slot(idx: int, n_slots: int, max_slot: int) -> int:
    return max(0, min(idx, min(n_slots - 1, max_slot)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="models/looped-qwen4/ckpt_best.safetensors")
    ap.add_argument("--meta", default="models/looped-qwen4/ckpt_best.json")
    ap.add_argument("--out", default="models/looped-qwen4/loop_t2_prefolded.bin")
    ap.add_argument("--num-passes", type=int, default=2, help="Total passes T (2 => p_idx=0, rem_idx=0)")
    ap.add_argument("--pass-idx", type=int, default=0, help="Extra-pass index (0 for pass 1 of T=2)")
    args = ap.parse_args()

    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    cfg = meta["loop_config"]
    tensors = load_file(args.ckpt)

    core_start = int(cfg["core_start"])
    core_end = int(cfg["core_end"])
    hc_count = int(cfg["hc_count"])
    hidden = int(cfg["hidden_size"])
    rank = int(cfg["entry_rank"])
    mixer_layers = [int(x) for x in cfg["mixer_layers"]]
    delta_rms_match = bool(cfg.get("delta_rms_match", True))
    max_slot = int(cfg.get("max_trained_passes", 3)) - 2  # T=3 => max extra pass idx = 1

    p_idx = args.pass_idx
    rem_idx = max(0, (args.num_passes - 1) - 1 - p_idx)

    # Pre-fold WorkspaceEntry
    gs = tensors["workspace_entry.g_state_base"].float().reshape(-1).clone()
    gm = tensors["workspace_entry.g_mix_base"].float().reshape(-1).clone()
    if "workspace_entry.g_state_pass" in tensors:
        ns = tensors["workspace_entry.g_state_pass"].shape[0]
        pi = clamp_slot(p_idx, ns, max_slot)
        ri = clamp_slot(rem_idx, ns, max_slot)
        gs = gs + tensors["workspace_entry.g_state_pass"][pi].float().reshape(-1) + tensors["workspace_entry.g_state_rem"][ri].float().reshape(-1)
        gm = gm + tensors["workspace_entry.g_mix_pass"][pi].float().reshape(-1) + tensors["workspace_entry.g_mix_rem"][ri].float().reshape(-1)
    gs_eff = torch.tanh(gs)
    gm_eff = torch.tanh(gm) if delta_rms_match else gm
    norm_s_w = tensors["workspace_entry.norm_s.weight"].float().reshape(-1)
    norm_a_w = tensors["workspace_entry.norm_a.weight"].float().reshape(-1)
    entry_a = tensors["workspace_entry.entry_a"].float().contiguous()  # [128, 16384]
    entry_b = tensors["workspace_entry.entry_b"].float().contiguous()  # [8192, 128]

    out_path = Path(args.out)
    with open(out_path, "wb") as f:
        f.write(b"Q4LP")
        f.write(struct.pack("<6i", 1, core_start, core_end, hc_count, hidden, rank))
        f.write(struct.pack("<i", len(mixer_layers)))
        f.write(struct.pack(f"<{len(mixer_layers)}i", *mixer_layers))
        for t in (norm_s_w, norm_a_w, entry_a, entry_b, gs_eff, gm_eff):
            f.write(t.numpy().tobytes())
        for il in mixer_layers:
            pfx = f"cross_pass_mixers.{il}."
            g = tensors[f"{pfx}gamma"].float().reshape(-1).clone()
            dk = tensors[f"{pfx}delta_kappa"].float().reshape(-1).clone()
            if f"{pfx}gamma_pass" in tensors:
                ns = tensors[f"{pfx}gamma_pass"].shape[0]
                pi = clamp_slot(p_idx, ns, max_slot)
                ri = clamp_slot(rem_idx, ns, max_slot)
                g = g + tensors[f"{pfx}gamma_pass"][pi].float().reshape(-1) + tensors[f"{pfx}gamma_rem"][ri].float().reshape(-1)
                dk = dk + tensors[f"{pfx}dkappa_pass"][pi].float().reshape(-1) + tensors[f"{pfx}dkappa_rem"][ri].float().reshape(-1)
            g_eff = torch.tanh(g) if delta_rms_match else g
            dk_eff = torch.tanh(dk) if delta_rms_match else dk
            norm_w = tensors[f"{pfx}norm.weight"].float().reshape(-1)
            mix_a = tensors[f"{pfx}mix_a"].float().contiguous()  # [128, 8192]
            mix_b = tensors[f"{pfx}mix_b"].float().contiguous()  # [8192, 128]
            for t in (norm_w, mix_a, mix_b, g_eff, dk_eff):
                f.write(t.numpy().tobytes())

    print(f"Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | T={args.num_passes} p_idx={p_idx} rem_idx={rem_idx} | mean|gs_eff|={gs_eff.abs().mean():.4f} max|gs_eff|={gs_eff.abs().max():.4f}")


if __name__ == "__main__":
    main()
