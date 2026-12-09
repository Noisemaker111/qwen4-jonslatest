#!/bin/bash
# Colab GPU job: the engine's per-token work counters (STRATA_COUNTERS=1, PolyStrata branch opt/hw-counters) on a cloud
# card, run exactly as on the 3070 (bench/counters_run.py: same prompts, latest's args, pinned placement, the VRAM pool
# capped to the 3070's and STRATA_GPU_EXPERTS=N), plus the card's own constants (bench/hw_consts.py).  The counts must
# match the 3070's (tools/hw_predict.py --match); the timings are this card's, and only the counts carry over.
# Packed alongside (python colab/job.py pack-run <session> colab/job_poly_counters.sh <files> --env GPU_EXPERTS=N ...):
#   hwc_base.tar.gz   `git -c core.autocrlf=false archive <base> engine` of the PolyStrata clone (LF)
#   hwc.diff.tar      diffs/hwcounters.diff = `git diff --binary <base> opt/hw-counters -- engine`
#   hwc_tools.tar     bench/{counters_run,hw_consts}.py bench/{hw_consts.cu,mem_read_bw.cpp} tools/hw_predict.py
#                     tools/qwen4-gateway/polystrata-obliterated-iq4.json bench/logs/branch_check/prompt_{long,short}.txt
#                     tools/qwen4-gateway/obl-iq4.eprof (paths kept)
# Env: GPU_EXPERTS (the 3070 run's cache size), POOL_MIB (default 6000), ARMS ("on off").  Result: /content/hwc/result.json
set -euo pipefail
source /content/lib_job.sh
# preflight: the packed inputs and the build/run tools, before any download or build
for f in /content/hwc_base.tar.gz /content/hwc.diff.tar /content/hwc_tools.tar; do
    [ -s "$f" ] || { echo "FATAL: $f not packed" >&2; exit 1; }
done
for t in nvidia-smi nvcc cmake git g++ python3; do  # ccache + ninja come with poly_ccache_restore
    command -v "$t" >/dev/null || { echo "FATAL: $t missing" >&2; exit 1; }
done
ls /usr/local/cuda/extras/CUPTI/include/cupti.h >/dev/null || { echo "FATAL: CUPTI headers missing" >&2; exit 1; }
HWC=/content/hwc; Q=$HWC/q4; mkdir -p $HWC/src $HWC/bin $HWC/model $HWC/logs $Q
tar -xf /content/hwc_tools.tar -C $Q
tar -xf /content/hwc.diff.tar -C $HWC
for f in bench/counters_run.py bench/hw_consts.py bench/hw_consts.cu bench/mem_read_bw.cpp tools/hw_predict.py \
         tools/qwen4-gateway/obl-iq4.eprof bench/logs/branch_check/prompt_long.txt bench/logs/branch_check/prompt_short.txt; do
    [ -s "$Q/$f" ] || { echo "FATAL: $f missing from hwc_tools.tar" >&2; exit 1; }
done
export CCACHE_DIR=/content/ccache CCACHE_BASEDIR=$HWC/src CCACHE_NOHASHDIR=1 CCACHE_MAXSIZE=20G CCACHE_SLOPPINESS=pch_defines,time_macros
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true; nproc; free -g | head -2

SHARD1=$HWC/model/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf
SHARD2=$HWC/model/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00002-of-00002.gguf
publish_stage download running "latest shards"
# the engine-check VM (job_poly_branch_check.sh) already holds the verified pair: link it, never a second copy
if [ -f /content/pb/model/verified ]; then
    ln -sf /content/pb/model/$(basename $SHARD1) $SHARD1; ln -sf /content/pb/model/$(basename $SHARD2) $SHARD2
    touch $HWC/model/verified
fi
( [ -f $HWC/model/verified ] || { fetch_pinned obl_iq4_shard1 $SHARD1 && fetch_pinned q8_ple_shard2 $SHARD2 \
    && touch $HWC/model/verified; } ) > $HWC/logs/download.log 2>&1 & DL=$!

# --- build: base archive + the counters diff, from the Drive prebuilt cache when someone built it already ---
key=$( (echo hwc-v1; cat /content/hwc_base.tar.gz $HWC/diffs/hwcounters.diff) | sha256sum | cut -c1-16)
if ! poly_cached_get $HWC/bin "$key" "86;89" strata-poly; then
    poly_ccache_restore
    d=$HWC/src/tree; rm -rf $d; mkdir -p $d && tar -xzf /content/hwc_base.tar.gz -C $d
    (cd $d && git init -q . && git apply --binary $HWC/diffs/hwcounters.diff) || { echo "diff did not apply"; exit 1; }
    publish_stage build running "$key"
    t0=$SECONDS
    # shellcheck disable=SC2086  # the recipe poly_key() hashes, word for word
    cmake -S $d/engine -B $d/engine/build -G Ninja $POLY_CMAKE_FLAGS "-DCMAKE_CUDA_ARCHITECTURES=86;89" \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
        > $HWC/logs/cmake.log 2>&1 || { tail -30 $HWC/logs/cmake.log; exit 1; }
    grep -i "cupti" $HWC/logs/cmake.log || true
    cmake --build $d/engine/build -j "$(nproc)" --target strata-poly > $HWC/logs/build.log 2>&1 \
        || { grep -m30 -B2 -A12 "error" $HWC/logs/build.log; exit 1; }
    cp -f $d/engine/build/strata-poly $HWC/bin/ 2>/dev/null || find $d/engine/build -name strata-poly -type f -exec cp -f {} $HWC/bin/ \;
    echo "built in $((SECONDS - t0)) s"
    poly_cached_put $HWC/bin "$key" "86;89" strata-poly
    poly_ccache_save || true
fi

publish_stage consts running "hw_consts"
python3 $Q/bench/hw_consts.py --no-lock --write $HWC/consts.json > $HWC/logs/consts.txt 2>&1 || cat $HWC/logs/consts.txt
cat $HWC/logs/consts.txt | head -40

wait $DL || { cat $HWC/logs/download.log; exit 1; }
[ -f $HWC/model/verified ] || { cat $HWC/logs/download.log; exit 1; }

publish_stage counters running "arms ${ARMS:-on off}"
# the 3900X has no AVX-512: the CPU experts run the AVX2 kernels here too, so the tokens (and routing) match the PC's
export STRATA_FORCE_ISA=avx2
ARGS=(--bin $HWC/bin/strata-poly --model $SHARD1 --eprof $Q/tools/qwen4-gateway/obl-iq4.eprof
      --cfg $Q/tools/qwen4-gateway/polystrata-obliterated-iq4.json
      --prompts $Q/bench/logs/branch_check/prompt_long.txt:128 $Q/bench/logs/branch_check/prompt_short.txt:256
      --pool-mib "${POOL_MIB:-6000}" --no-lock --out $HWC/result.json)
[ -n "${GPU_EXPERTS:-}" ] && ARGS+=(--gpu-experts "$GPU_EXPERTS")
for a in ${ARMS:-on off}; do ARGS+=(--arm $a); done
python3 $Q/bench/counters_run.py "${ARGS[@]}"
python3 - <<'EOF'
import json
r = json.load(open("/content/hwc/result.json"))
r["consts"] = json.load(open("/content/hwc/consts.json")).get("measured")
json.dump(r, open("/content/hwc/result.json", "w"), indent=1)
print("bit_exact", r.get("bit_exact"))
EOF
prebuilt_wait || true
publish_stage done succeeded "result.json"
