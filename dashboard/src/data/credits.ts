export interface CreditLink {
  label: string;
  href: string;
}

export interface CreditEntry {
  id: string;
  category:
    | "Core Inference Engine & Serving Runtime"
    | "Models, Weights & Speculative Drafters"
    | "KV-Cache, Quantization & Reasoning Research"
    | "Telemetry, Dashboard & Developer Tooling";
  name: string;
  authors: string;
  links: readonly CreditLink[];
  contribution: string;
}

export const RESEARCH_CREDITS: readonly CreditEntry[] = [
  {
    id: "polystrata",
    category: "Core Inference Engine & Serving Runtime",
    name: "PolyStrata",
    authors: "VecSzn",
    links: [
      { label: "simplexai-labs/PolyStrata", href: "https://github.com/simplexai-labs/PolyStrata" },
      { label: "@VecSzn", href: "https://github.com/VecSzn" },
    ],
    contribution:
      "Primary inference engine (strata-poly), CUDA/AVX2 MoE expert streaming, native DFlash2 CUDA drafter, GGML_TYPE_NVFP4 W4A8/AVX2 kernels, BasinKV integration, and OpenAI/Anthropic server.",
  },
  {
    id: "strata",
    category: "Core Inference Engine & Serving Runtime",
    name: "Strata",
    authors: "Niko1221",
    links: [
      { label: "Niko1221/Strata", href: "https://github.com/Niko1221/Strata" },
      { label: "@Niko1221", href: "https://github.com/Niko1221" },
    ],
    contribution:
      "Foundational hybrid GPU+RAM MoE architecture and prefill/decode kernels that PolyStrata builds upon.",
  },
  {
    id: "basalt-nvfp4",
    category: "Core Inference Engine & Serving Runtime",
    name: "Basalt & Qwen4-Basalt-NVFP4",
    authors: "Lasse (Maxrio9 / @lasse_ai), Niklas Lenz (Nipale-ai / @niklaslenz_ai), jesdga95",
    links: [
      { label: "aktor-lab/Qwen4-Basalt-NVFP4", href: "https://github.com/aktor-lab/Qwen4-Basalt-NVFP4" },
      { label: "Maxrio9/basalt", href: "https://github.com/Maxrio9/basalt" },
      { label: "jesdga95/basalt", href: "https://github.com/jesdga95/basalt" },
      { label: "Maxrio9", href: "https://github.com/Maxrio9" },
      { label: "Nipale-ai", href: "https://github.com/Nipale-ai" },
    ],
    contribution:
      "Verified Qwen4-35B-A3B NVFP4 serving recipes, two-term FP4 activation design (nvfp4_x2), --answer-room 0 mid-stream re-prefill hygiene finding, --ple-io RAM/direct PLE I/O strategy, pinned expert cache (--adapt-swaps 0) multi-chat scaling insights, and strict bit-exact parity benchmark discipline.",
  },
  {
    id: "llama-cpp",
    category: "Core Inference Engine & Serving Runtime",
    name: "llama.cpp & ggml",
    authors: "Georgi Gerganov & contributors",
    links: [{ label: "ggml-org/llama.cpp", href: "https://github.com/ggml-org/llama.cpp" }],
    contribution:
      "GGUF format, llama-quantize, llama-imatrix, llama-perplexity KLD evaluation, MMQ CUDA tiles, and early Round 1–12 experiments.",
  },
  {
    id: "qwen4",
    category: "Models, Weights & Speculative Drafters",
    name: "Qwen4-35B-A3B",
    authors: "Qwen Team (Alibaba)",
    links: [{ label: "huggingface.co/Qwen", href: "https://huggingface.co/Qwen" }],
    contribution:
      "Base 35B-A3B hybrid Gated-DeltaNet / Sparse-Attention MoE model with 4-stream hyper-connections, 20.3 GB per-layer n-gram embeddings (PLE), and embedded blk.40 MTP head.",
  },
  {
    id: "obliteratus-dmognie",
    category: "Models, Weights & Speculative Drafters",
    name: "OBLITERATUS & dmognie GGUF",
    authors: "Pliny the Prompter (elder-plinius), Joseph Magly (jmagly / manitcor), Pliny the Younger, Lysios Research, dmognie",
    links: [
      {
        label: "elder-plinius/OBLITERATUS",
        href: "https://github.com/elder-plinius/OBLITERATUS",
      },
      {
        label: "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED",
        href: "https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED",
      },
      {
        label: "dmognie/Qwen4-35B-A3B-OBLITERATED-GGUF",
        href: "https://huggingface.co/dmognie/Qwen4-35B-A3B-OBLITERATED-GGUF",
      },
    ],
    contribution:
      "Uncensored model weights, Q8_0 / UD-IQ4_XS GGUF distributions, and the native GGUF toolkit (features outlier profiling, optimize DP bit allocator, transactional patch, gguf_cot_knob.py, moe_observation.py).",
  },
  {
    id: "unsloth",
    category: "Models, Weights & Speculative Drafters",
    name: "Unsloth Dynamic Quantization",
    authors: "Unsloth",
    links: [{ label: "huggingface.co/unsloth", href: "https://huggingface.co/unsloth" }],
    contribution: "Dynamic GGUF mixed-precision recipes (UD-IQ4_XS, UD-IQ2_XXS) and Qwen4 GGUF layout conventions.",
  },
  {
    id: "radixark-dflash2",
    category: "Models, Weights & Speculative Drafters",
    name: "RadixArk DFlash2 & SpecForge",
    authors: "RadixArk",
    links: [
      {
        label: "RadixArk/Qwen4-35B-A3B-Dflash2",
        href: "https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2",
      },
    ],
    contribution:
      "5-layer causal GQA + grouped dynamic causal-conv speculative drafter and rank-256 top-16 CandidateSelector training objective (DFlash2Objective), warm-start recalibrated onto OBLITERATUS.",
  },
  {
    id: "basinkv",
    category: "KV-Cache, Quantization & Reasoning Research",
    name: "BasinKV",
    authors: "Zellige AI (Apache-2.0)",
    links: [{ label: "PolyStrata BasinKV", href: "https://github.com/simplexai-labs/PolyStrata" }],
    contribution:
      "Fixed GPU hot-slab sparse KV cache with a host-RAM cold tier (latest runs its Quest index with int8 KV; SphereIndex / WHT-INT4 are its other options) enabling 266K context on an 8 GB card.",
  },
  {
    id: "oasiskv",
    category: "KV-Cache, Quantization & Reasoning Research",
    name: "OasisKV",
    authors: "Xiao, Cho, et al. (2026)",
    links: [{ label: "arXiv:2608.08097", href: "https://arxiv.org/abs/2608.08097" }],
    contribution: "Lookahead-prefetch architecture paired with BasinKV inside PolyStrata.",
  },
  {
    id: "looped-qwen4",
    category: "KV-Cache, Quantization & Reasoning Research",
    name: "Looped-Qwen4 & LoopCD-Hidden",
    authors: "jasontitus, sliderforthewin",
    links: [
      { label: "jasontitus/loopedqwen", href: "https://github.com/jasontitus/loopedqwen" },
      {
        label: "sliderforthewin/Looped-Qwen4-35B-A3B",
        href: "https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B",
      },
    ],
    contribution:
      "Recurrent layer-looping (T=2) and hidden-state contrastive decoding (LoopCD-Hidden) for test-time accuracy scaling.",
  },
  {
    id: "gptq",
    category: "KV-Cache, Quantization & Reasoning Research",
    name: "GPTQ",
    authors: "Frantar et al.",
    links: [{ label: "arXiv:2210.17323", href: "https://arxiv.org/abs/2210.17323" }],
    contribution:
      "Hessian-aware second-order post-training quantization adapted for per-expert Qwen4 IQ4_XS / Q6_K quantization (colab/gptq_quant.py, colab/q4_hdump.patch).",
  },
  {
    id: "quarot-spinquant",
    category: "KV-Cache, Quantization & Reasoning Research",
    name: "QuaRot & SpinQuant",
    authors: "Ashkboos et al.; Liu et al.",
    links: [
      { label: "arXiv:2404.00456", href: "https://arxiv.org/abs/2404.00456" },
      { label: "arXiv:2405.16406", href: "https://arxiv.org/abs/2405.16406" },
    ],
    contribution: "Walsh-Hadamard outlier rotation techniques for low-bit weight and KV quantization.",
  },
  {
    id: "trellis-gyro",
    category: "KV-Cache, Quantization & Reasoning Research",
    name: "Trellis / Gyro Quantization (QTIP)",
    authors: "Tseng et al. & PolyStrata",
    links: [{ label: "arXiv:2406.11235", href: "https://arxiv.org/abs/2406.11235" }],
    contribution: "Trellis-coded low-bit expert compression (PolyStrata native trellis types ids 144..149).",
  },
  {
    id: "dashboard-stack",
    category: "Telemetry, Dashboard & Developer Tooling",
    name: "Ratstack, TanStack, Effect, Recharts & Cloudflare Workers/D1",
    authors: "Open-source maintainers",
    links: [
      { label: "TanStack", href: "https://tanstack.com" },
      { label: "Effect", href: "https://effect.website" },
      { label: "Recharts", href: "https://recharts.org" },
    ],
    contribution: "Live observability hub and real-time D1 telemetry dashboard (dashboard/).",
  },
  {
    id: "opencode-t3",
    category: "Telemetry, Dashboard & Developer Tooling",
    name: "OpenCode & T3 Code",
    authors: "OpenCode & T3 Code contributors",
    links: [{ label: "OpenCode", href: "https://opencode.ai" }],
    contribution: "Agentic coding harness and multi-thread orchestration used for real cold-start proofs.",
  },
];

export const CREDIT_CATEGORIES = [
  "Core Inference Engine & Serving Runtime",
  "Models, Weights & Speculative Drafters",
  "KV-Cache, Quantization & Reasoning Research",
  "Telemetry, Dashboard & Developer Tooling",
] as const;
