#!/bin/bash
set -e
R=/srv/qwen4
B=$R/llama.cpp/build/bin
Q8=$R/models/OBLITERATED_Q8/Qwen4-35B-A3B-OBLITERATED-Q8_0.gguf
IM=$R/models/imatrix_unsloth.gguf_file
OUT=$R/models/OBLITERATED_MINE
mkdir -p "$OUT" "$R/kld" "$R/logs"

while [ ! -f "$OUT/q4_hq.done" ]; do
    sleep 30
done

# E2: Q4-HQ-Core (strictly 4-bit+ OBLITERATUS: Q4-HQ + Q6_K on blk.24..31 ffn_down_exps, the #1 KLD lever)
cat << 'RECIPE' > "$OUT/obl_q4_hq_core.recipe"
output.weight=Q8_0
token_embd.weight=Q8_0
\.hc_.*_up\.weight=Q8_0
blk\.(2[4-9]|3[01])\.ffn_down_exps\.weight=Q6_K
\.ffn_.*_exps\.weight=IQ4_XS
RECIPE

ARGS=()
while IFS= read -r line; do
    [ -n "$line" ] && ARGS+=(--tensor-type "$line")
done < "$OUT/obl_q4_hq_core.recipe"

TARGET="$OUT/Qwen4-35B-A3B-OBLITERATED-Q4-HQ-Core.gguf"
$B/llama-quantize --allow-requantize --imatrix "$IM" "${ARGS[@]}" "$Q8" "$TARGET" IQ4_XS "$(nproc)" > "$R/logs/quant_obl_q4_hq_core.log" 2>&1

KC="-f $R/kld_corpus.txt -c 512 --chunks 32 -ngl 0 -t $(nproc)"
$B/llama-perplexity -m "$TARGET" $KC --kl-divergence-base "$R/kld/obl_q8_base.kld" --kl-divergence > "$R/logs/kld_obl_q4_hq_core.log" 2>&1
echo "DONE $(ls -lh "$TARGET")" > "$OUT/q4_hq_core.done"
