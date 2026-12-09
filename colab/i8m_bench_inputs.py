"""Cut poly_i8m_bench's inputs (PolyStrata engine/src/poly/i8m_bench.cu) out of latest's UD-IQ4_XS shard 1: one
layer's tensors as stored, raw bytes, one file each.  Runs on the Colab VM (job_poly_branch_check.sh PHASE=kernel).

  python3 i8m_bench_inputs.py SHARD1.gguf OUT_DIR

gate/up/down = blk.0's 256 experts (IQ4_XS, IQ4_XS, Q4_K); qkvg = blk.0.attn_qkv_gate (Q5_K 2048 -> 12288);
q8q = blk.3.attn_q (Q8_0 2048 -> 8192); q8out = blk.0.ssm_out (Q8_0 4096 -> 2048); hcup = blk.0.hc_attn_up
(Q6_K 256 -> 8192); hcdown = blk.0.hc_attn_down_inject (Q8_0 8192 -> 260).  The bench checks each file's size.
"""
import sys
from pathlib import Path

from gguf import GGUFReader

FILES = {"gate": "blk.0.ffn_gate_exps.weight", "up": "blk.0.ffn_up_exps.weight", "down": "blk.0.ffn_down_exps.weight",
         "qkvg": "blk.0.attn_qkv_gate.weight", "q8q": "blk.3.attn_q.weight", "q8out": "blk.0.ssm_out.weight",
         "hcup": "blk.0.hc_attn_up.weight", "hcdown": "blk.0.hc_attn_down_inject.weight"}


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    tensors = {t.name: t for t in GGUFReader(str(src)).tensors}
    for f, name in FILES.items():
        t = tensors[name]
        data = t.data.tobytes()
        assert len(data) == t.n_bytes, (name, len(data), t.n_bytes)
        (out / f"{f}.bin").write_bytes(data)
        print(f"{f}.bin <- {name} {t.tensor_type.name} {[int(x) for x in t.shape]} {len(data)} bytes")


if __name__ == "__main__":
    main()
