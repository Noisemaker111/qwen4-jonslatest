#!/usr/bin/env python3
"""Convert the HF Qwen4 checkpoint to shard 1 of a 2-shard GGUF *without* the n-gram PLE table.

The BF16 PLE table alone is ~41 GB; leaving it out lets a BF16 (or F32) GGUF be scored next to an existing
Q8_0 PLE shard 2 (same table, already on disk) on a box without room for both. Shard 1 gets the split keys
llama.cpp expects; put it next to a hardlink of the PLE shard named `<prefix>-00002-of-00002.gguf`.

  python convert_core_shard.py LLAMA_CPP_DIR --remote OBLITERATUS/Qwen4-35B-A3B-OBLITERATED \
      --outtype bf16 --outfile DIR/<prefix>-00001-of-00002.gguf --total-tensors 882 --ple-row-dim 128

Every argument after LLAMA_CPP_DIR except --total-tensors / --ple-row-dim goes to convert_hf_to_gguf.py.
"""
from __future__ import annotations

import argparse
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("llama_cpp")
    ap.add_argument("--total-tensors", type=int, required=True, help="tensors in shard 1 + shard 2")
    ap.add_argument("--ple-row-dim", type=int, required=True, help="per-layer input width (n-gram row dim)")
    a, rest = ap.parse_known_args()
    sys.path.insert(0, a.llama_cpp)
    sys.path.insert(0, f"{a.llama_cpp}/gguf-py")
    import convert_hf_to_gguf as conv
    from conversion import qwen4exp

    cls = qwen4exp.Qwen4ExpTextModel
    base_filter = cls.filter_tensors.__func__

    def filter_tensors(c, item):
        if ".ngram_embedding.shard_" in item[0]:
            return None
        return base_filter(c, item)

    base_params = cls.set_gguf_parameters

    def set_gguf_parameters(self):
        self._ple_row_dim = a.ple_row_dim  # normally learnt from the shards this run skips
        base_params(self)
        w = self.gguf_writer
        w.add_uint16("split.no", 0)
        w.add_uint16("split.count", 2)
        w.add_int32("split.tensors.count", a.total_tensors)

    # gguf's remote reader sends one un-retried request per tensor through huggingface.co's rate-limited
    # redirect; a single reset kills a 70 GB conversion, so read through the fetcher's retrying CDN ranges
    from pathlib import Path
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here), str(here.parents[1] / "tools")]
    from fetch_safetensors_subset import get_range, http_size
    import gguf.utility as gu

    def get_data_by_range(c, url, start, size=-1):
        if size < 0:  # whole file from `start` (the index json)
            size = http_size(url) - start
        step = 64 << 20
        return b"".join(get_range(url, start + o, min(step, size - o)) for o in range(0, size, step))

    gu.SafetensorRemote.get_data_by_range = classmethod(get_data_by_range)
    cls.filter_tensors = classmethod(filter_tensors)
    cls.set_gguf_parameters = set_gguf_parameters
    sys.argv = ["convert_hf_to_gguf.py"] + rest
    conv.main()


if __name__ == "__main__":
    main()
