# Third-party material in this repo

The MIT license in `LICENSE` covers this project's own code and documents only. These parts come from elsewhere and keep their own terms:

| Path | What | Source | License |
|---|---|---|---|
| `bench/datasets.json`, `bench/datasets_full.json` | HumanEval problems (164) and GSM8K test questions (1,319) used by the quality gate | [openai/human-eval](https://github.com/openai/human-eval), [openai/grade-school-math](https://github.com/openai/grade-school-math) | MIT (both) |
| `bench/kld_corpus.txt` | KLD calibration text: llama.cpp documentation and source excerpts, GSM8K items, and this project's own notes and code. Pinned by sha256; do not edit | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), GSM8K | MIT |
| `colab/q4_hdump.patch`, `bench/parity/llama_dump.cpp` | A patch to and a tool built against llama.cpp | llama.cpp | MIT |
| `bench/frontier_eval.py` (prompt templates and graders only) | GPQA / AIME / LiveCodeBench prompt format follows OpenAI simple-evals | [openai/simple-evals](https://github.com/openai/simple-evals) | MIT |

**Not included, downloaded at run time**: GPQA Diamond (its authors ask that its questions not be posted in plain text online, so no questions, answers or model transcripts of it are in this repo, only scores and item ids), AIME 2025/2026 (MathArena on Hugging Face), LiveCodeBench v6. `bench/frontier_eval.py` fetches each from a pinned revision into a local, git-ignored `data/` folder.

**Needed but not included**: `tools/profile_obliterated_gguf.py` imports [OBLITERATUS](https://github.com/elder-plinius/OBLITERATUS), which is AGPL-3.0-or-later; install it yourself. The engine ([PolyStrata](https://github.com/simplexai-labs/PolyStrata), MIT) and the model weights (Qwen4 and OBLITERATUS, Apache-2.0) are separate downloads. JavaScript dependencies of `dashboard/` are fetched by `bun install` from `dashboard/bun.lock` and keep their own licenses.
