---
license: apache-2.0
base_model: OBLITERATUS/Qwen4-35B-A3B-OBLITERATED
base_model_relation: quantized
tags:
  - gguf
  - qwen4
  - polystrata
---
<!-- Source of the Hugging Face repo's README.md: edit here, then `hf upload Noisemaker11/Qwen4-35B-A3B-OBLITERATED-PolyStrata-GGUF docs/HF_MODEL_CARD.md README.md`. -->

# Qwen4-35B-A3B-OBLITERATED, PolyStrata builds

Two quantized builds of `Qwen4-35B-A3B-OBLITERATED` made to run on one RTX 3070 (8 GB) with 64 GB of DDR4, served by the PolyStrata engine. Released under Apache-2.0, the license of the models they are made from (`Qwen/Qwen4-35B-A3B`, its abliteration `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`, and the GGUF conversion `dmognie/Qwen4-35B-A3B-OBLITERATED-GGUF`). The tools, benches and the full measurement log are in the project repo, <https://github.com/Noisemaker111/qwen4-jonslatest>; the engine fork they run on is <https://github.com/Noisemaker111/PolyStrata> (branch `jonslatest`).

## Files

Each build is two GGUF shards. Shard 1 holds the model weights. Shard 2 holds the per-layer embedding table at `Q8_0` and is the same file, byte for byte, in both folders.

| Folder | Shard | Size (bytes) | sha256 |
|---|---|---|---|
| `UD-IQ4_XS-Q8PLE/` | `...-00001-of-00002.gguf` | 20,516,283,072 | `eb26c602aeb8bc88f0092f5409366cf023492c4c7db3ed98fcd81e1ad8ce26d4` |
| `UD-IQ4_XS-Q8PLE/` | `...-00002-of-00002.gguf` | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| `DP-Q6Q8-29G/` | `...-00001-of-00002.gguf` | 31,534,440,608 | `116ed2253f63429b1758ad4461dd21ca7268d181b39771dc759fad4ce1c518b6` |
| `DP-Q6Q8-29G/` | `...-00002-of-00002.gguf` | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |

## The two builds

Measured on an RTX 3070 8 GB, Ryzen 9 3900X, 64 GB DDR4-3200, PolyStrata fork branch `jonslatest` at `554d31b` (2026-12-09), 266,240-token context. KLD is against the `Q8_0` build of the same model on the same backend, on a pinned 32 x 512-token corpus; `Q8_0` against itself across a flash-attention toggle is 0.0166, and the unquantized BF16 weights against `Q8_0` are 0.0249.

| | `UD-IQ4_XS-Q8PLE` (fast) | `DP-Q6Q8-29G` (smart) |
|---|---|---|
| Weights | 4-bit `UD-IQ4_XS` | mixed 6-bit / 8-bit, chosen per tensor by dynamic programming |
| KLD vs `Q8_0` (PolyStrata on the 3070) | 0.057 | 0.0230 |
| KLD vs `Q8_0` (llama.cpp on CPU, same corpus) | 0.062 | 0.0240 |
| One chat | 66-70 tokens/s | 37-45 tokens/s |
| Four chats at once | 118 tokens/s total on the engine bench, about 80 through the gateway | not measured |
| First reasoning token, fresh 14.8K-token prompt, engine already started | 6.4 s | not measured |
| First reasoning token, a real OpenCode first chat (19.6K tokens), engine not yet started | 14.2 s | not measured |
| 40-task HumanEval + GSM8K gate | 38/40 | not run on this engine |

Exam scores exist for the 4-bit build only, on earlier engine commits: GPQA Diamond 173/198 (87.4%), AIME 2025 28/30, AIME 2026 29/30, LiveCodeBench v6 30 of the first 36 problems. A run at Qwen's official thinking settings (temperature 1.0, up to 262,144 tokens) on 2026-12-09 was stopped before it finished, so it gives no exam score; on the items both the fast build and a `Q8_0` reference answered, the two were not measurably apart (GPQA +1.1 points on 178 items, AIME 2025 -4.2 on 24, AIME 2026 0.0 on 30, LiveCodeBench -9.2 on 65; none significant, and the answered items lean easy). `DP-Q6Q8-29G` has no exam score.

## Loading

These shards load in PolyStrata (`strata-poly`, upstream <https://github.com/simplexai-labs/PolyStrata>; the numbers here are from the fork's `jonslatest` branch with the launch flags in the project repo's `tools/qwen4-gateway/`). Stock llama.cpp refuses shard 1 because it carries no `split.tensors.count`. Sampling used for every number above: thinking on, temperature 0.6, top_p 0.95, top_k 20; non-thinking uses temperature 0.7, top_p 0.8, top_k 20, presence penalty 1.5.

## Where they come from

Quantized from `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` (an abliteration of Qwen's `Qwen4-35B-A3B`), starting from the GGUF files in `dmognie/Qwen4-35B-A3B-OBLITERATED-GGUF`. All three are Apache-2.0. An abliterated model has had its refusal behaviour removed: it will answer things the original declines, and what you do with it is on you. The yardstick `Q8_0` the KLD numbers refer to has sha256 prefix `d3ca8df1`.

## What is not finished

The fast build misses the project's own quality bar (KLD no worse than `Q8_0`'s own noise, 0.025): 0.057. Three recovery attempts were measured and did not close it: KL-healing (0.0573 to 0.0538), a looped prompt read (worse on every measure), and plain mixed-precision builds at 20 and 24 GiB (0.045 and 0.033). The smart build meets the bar and is slower. A 256K-token prompt on the 3070 itself stops at the PC's 80 C safety limit, not at memory; 256K and 512K recall passed on a cloud card capped to the 3070's VRAM. The project repo's `STATE.md` lists every open end.

