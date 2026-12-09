#!/bin/bash
# CPU job, run on the VPS as the qwen4 login (ROOT=/srv/qwen4; PART=down|up|all): price list for the speed-aware allocator. For each tensor group, a copy of Unsloth's
# UD-IQ2_XXS with only that group one quant step up (better) or down (smaller, faster), and its KLD vs Q8_0 on the
# PC's KLD corpus. Results: $R/scan_results.txt as "label kld same_top size_GiB". Log: $R/logs/scan.log.
set -e
R=${ROOT:-/content}  # /content on Colab, /srv/qwen4 on the VPS
export PATH=$R/venv/bin:$PATH
mkdir -p $R/logs $R/models $R/scan $R/kld
cd $R
# downloads are capped (DL_RATE, default 60 MB/s, Jon 2026-12-05: 60-80 stays fast without starving the link): the box's link also serves game servers and everyone's ssh
HF=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main
for f in Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf \
         UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf \
         imatrix_unsloth.gguf_file; do
    [ -f "$R/models/$f.done" ] && continue
    mkdir -p "$(dirname "$R/models/$f")"
    curl -sSfL -C - --limit-rate "${DL_RATE:-60M}" -o "$R/models/$f" "$HF/$f" && touch "$R/models/$f.done"
done
if [ ! -x llama.cpp/build/bin/llama-perplexity ]; then
    rm -rf llama.cpp
    git clone -q https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout -q 59b7165
    cmake -B build -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF > $R/logs/cmake.log 2>&1
    cmake --build build -j "$(nproc)" --target llama-perplexity llama-quantize > $R/logs/build.log 2>&1
    cd $R
fi
B=$R/llama.cpp/build/bin
Q8=$R/models/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
UD=$R/models/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
IM=$R/models/imatrix_unsloth.gguf_file
export GGML_BASE_LIB=$B/libggml-base.so GGUF_PY=$R/llama.cpp/gguf-py
ln -sf $R/models/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf $R/scan/v-00002-of-00002.gguf
KC="-f $R/kld_corpus.txt -c 512 --chunks 32 -ngl 0 -t $(nproc)"
[ -f $R/kld/q8_base.kld ] || $B/llama-perplexity -m $Q8 $KC --kl-divergence-base $R/kld/q8_base.kld > $R/logs/kld_base.log 2>&1

kld() { # label model
    grep -q "^$1 " $R/scan_results.txt 2>/dev/null && return
    $B/llama-perplexity -m "$2" $KC --kl-divergence-base $R/kld/q8_base.kld --kl-divergence > "$R/logs/kld_$1.log" 2>&1
    size=$(python -c "import os;print(round(os.path.getsize('$2')/2**30,3))")
    echo "$1 $(grep -m1 '^Mean    KLD' $R/logs/kld_$1.log | awk '{print $3}') $(grep -m1 '^Same top p' $R/logs/kld_$1.log | awk '{print $4}') $size" \
        | tee -a $R/scan_results.txt
}
probe() { # label rule...
    label=$1; shift
    grep -q "^$label " $R/scan_results.txt 2>/dev/null && return
    python $R/gguf_splice.py "$UD" $R/scan/v-00001-of-00002.gguf --imatrix "$IM" --mbps 100000 --threads "$(nproc)" "$@" \
        > "$R/logs/splice_$label.log" 2>&1 && kld "$label" $R/scan/v-00001-of-00002.gguf
    rm -f $R/scan/v-00001-of-00002.gguf
}
kld unsloth "$UD"
if [ "${PART:-all}" != up ]; then
# one step down: what each group's bytes are worth (smaller experts = more stay in VRAM, fewer PCIe misses)
probe dn_exp_gu_24_31 "blk\.(2[4-9]|3[01])\.ffn_(gate|up)_exps\.weight=q:iq2_xxs:$Q8"
probe dn_exp_gu_32_39 "blk\.3[2-9]\.ffn_(gate|up)_exps\.weight=q:iq2_xs:$Q8"
probe dn_exp_dn_00_23 "blk\.(\d|1\d|2[0-3])\.ffn_down_exps\.weight=q:iq2_xxs:$Q8"
probe dn_exp_dn_24_31 "blk\.(2[4-9]|3[01])\.ffn_down_exps\.weight=q:iq2_xs:$Q8"
probe dn_exp_dn_32_39 "blk\.3[2-9]\.ffn_down_exps\.weight=q:iq2_s:$Q8"
probe dn_shexp_q6     "blk\.\d+\.ffn_(gate|up|down)_shexp\.weight=q:q6_k:$Q8"
probe dn_inject_q6    "blk\.\d+\.hc_(attn|ffn)_down_inject\.weight=q:q6_k:$Q8"
probe dn_attn_q5      "blk\.\d+\.attn_(q|k|v|output)\.weight=q:q5_k:$Q8"
probe dn_ssm_out_q5   "blk\.\d+\.ssm_out\.weight=q:q5_k:$Q8"
fi
if [ "${PART:-all}" != down ]; then
# one step up: what extra bytes buy
probe up_exp_gu_00_07 "blk\.[0-7]\.ffn_(gate|up)_exps\.weight=q:iq2_xs:$Q8"
probe up_exp_gu_08_15 "blk\.(8|9|1[0-5])\.ffn_(gate|up)_exps\.weight=q:iq2_xs:$Q8"
probe up_exp_gu_16_23 "blk\.(1[6-9]|2[0-3])\.ffn_(gate|up)_exps\.weight=q:iq2_xs:$Q8"
probe up_exp_gu_24_31 "blk\.(2[4-9]|3[01])\.ffn_(gate|up)_exps\.weight=q:iq2_s:$Q8"
probe up_exp_gu_32_39 "blk\.3[2-9]\.ffn_(gate|up)_exps\.weight=q:iq3_xxs:$Q8"
probe up_exp_dn_00_23 "blk\.(\d|1\d|2[0-3])\.ffn_down_exps\.weight=q:iq2_s:$Q8"
probe up_exp_dn_24_31 "blk\.(2[4-9]|3[01])\.ffn_down_exps\.weight=q:iq3_xxs:$Q8"
probe up_exp_dn_32_39 "blk\.3[2-9]\.ffn_down_exps\.weight=q:iq3_s:$Q8"
probe up_hc_up_q8     "blk\.\d+\.hc_(attn|ffn)_up\.weight=copy:$Q8"
probe up_attn_q8      "blk\.\d+\.attn_(q|k|v|output)\.weight=copy:$Q8"
probe up_qkv_gate_q8  "blk\.\d+\.attn_qkv_gate\.weight=copy:$Q8"
probe up_ssm_out_q8   "blk\.\d+\.ssm_out\.weight=copy:$Q8"
probe up_output_q8    "output\.weight=copy:$Q8"
probe up_token_embd_q8 "token_embd\.weight=copy:$Q8"
fi
echo SCAN DONE
