#!/bin/bash
set -e
R=/srv/qwen4
B=$R/llama.cpp/build/bin
Q8=$R/models/OBLITERATED_Q8/Qwen4-35B-A3B-OBLITERATED-Q8_0.gguf
IM=$R/models/imatrix_unsloth.gguf_file
OUT=$R/models/OBLITERATED_MINE
mkdir -p "$OUT" "$R/kld" "$R/logs"

while [ ! -f "$OUT/q4_hq_core.done" ]; do
    sleep 30
done

# 97%+ Same top-p target: Q6_K experts & dense + Q8_0 output/token_embd/hc_up/PLE (~28 GB experts + 20.8 GB PLE)
cat << 'RECIPE' > "$OUT/obl_q6_97.recipe"
output.weight=Q8_0
token_embd.weight=Q8_0
\.hc_.*_up\.weight=Q8_0
\.ffn_.*_exps\.weight=Q6_K
RECIPE

ARGS=()
while IFS= read -r line; do
    [ -n "$line" ] && ARGS+=(--tensor-type "$line")
done < "$OUT/obl_q6_97.recipe"

TARGET="$OUT/Qwen4-35B-A3B-OBLITERATED-Q6-HQ.gguf"
$B/llama-quantize --allow-requantize --imatrix "$IM" "${ARGS[@]}" "$Q8" "$TARGET" Q6_K "$(nproc)" > "$R/logs/quant_obl_q6_hq.log" 2>&1

KC="-f $R/kld_corpus.txt -c 512 --chunks 32 -ngl 0 -t $(nproc)"
$B/llama-perplexity -m "$TARGET" $KC --kl-divergence-base "$R/kld/obl_q8_base.kld" --kl-divergence > "$R/logs/kld_obl_q6_hq.log" 2>&1
echo "DONE $(ls -lh "$TARGET")" > "$OUT/q6_hq.done"
