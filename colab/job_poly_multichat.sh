#!/bin/bash
# Colab GPU job, run on the engine-check VM (session qwen4_brcheck: /content/pb already holds the Linux+CUDA latest
# build, the model and the ccache of colab/job_poly_branch_check.sh): build opt/multichat-throughput (mc_base.tar.gz, an LF `git archive d20ad2a engine`, +
# diffs/multichat.diff) and check it with colab/poly_multichat_check.py - the grouped-expert kernel bit for bit, every
# chat of --check-batch K against its own solo greedy, solo GEN tokens vs latest, and N = 1/2/4/8 chats.
#   PHASE=smoke  build, kernel test, --check-batch 2 and serve N = 1, 2 on latest and the branch (smallest run first)
#   PHASE=all    every arm
# Every engine runs with STRATA_FORCE_ISA=avx2: the 3900X has no AVX-512, so the 3070 PC runs the AVX2 expert kernels.
# Timings are L4 timings with the VRAM pool capped to the 3070's (POOL_MIB), relative only.
set -euo pipefail
source /content/lib_job.sh
PHASE="${PHASE:-smoke}"
PB=/content/pb; export PB
mkdir -p $PB/bin $PB/src $PB/logs
cp -f /content/prompt_short.txt /content/prompt_long.txt /content/obl-iq4.eprof /content/latest_launch.json $PB/
export CCACHE_DIR=/content/ccache CCACHE_BASEDIR=$PB/src CCACHE_NOHASHDIR=1 CCACHE_MAXSIZE=20G CCACHE_SLOPPINESS=pch_defines,time_macros
command -v ccache >/dev/null || (apt-get -qq update && apt-get -qq install -y ccache ninja-build >/dev/null)
[ -f $PB/model/verified ] || { echo "PREFLIGHT: no verified model in $PB/model (run job_poly_branch_check.sh smoke first)"; exit 1; }

build() {  # build NAME targets...  (tree = mc_base.tar.gz [+ diffs/NAME.diff])
    local n=$1; shift; local d=$PB/src/$n key
    key=$( (echo mc-v1; cat /content/mc_base.tar.gz $([ $n = mcbase ] || echo /content/diffs/$n.diff)) | sha256sum | cut -c1-16)
    if [ -d $d ] && [ "$(cat $d/.tree_key 2>/dev/null)" != "$key" ]; then rm -rf $d; fi
    if [ ! -d $d ]; then
        mkdir -p $d && tar -xzf /content/mc_base.tar.gz -C $d
        if [ "$n" != mcbase ]; then
            (cd $d && git init -q . && git apply --binary /content/diffs/$n.diff) || { echo "$n: diff did not apply"; return 1; }
        fi
        echo "$key" > $d/.tree_key
    fi
    publish_stage "build_$n" running "$key"
    local t0=$SECONDS bd=$d/engine/build out=$PB/bin/$n
    cmake -S $d/engine -B $bd -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
        -DSTRATA_BUILD_POLY=ON -DSTRATA_BUILD_TESTS=ON -DSTRATA_Q6K_EXPERTS=ON "-DCMAKE_CUDA_ARCHITECTURES=86;89" \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
        > $PB/logs/cmake_$n.log 2>&1 || { tail -30 $PB/logs/cmake_$n.log; return 1; }
    cmake --build $bd -j "$(nproc)" --target "$@" > $PB/logs/build_$n.log 2>&1 \
        || { grep -m30 -B2 -A12 "error" $PB/logs/build_$n.log; return 1; }
    mkdir -p $out
    for t in "$@"; do find $bd -name $t -type f -perm -u+x -exec cp -f {} $out/ \; ; done
    echo "$n built in $((SECONDS - t0)) s: $*"
}

build mcbase strata-poly   # own folders: never the branch-check thread's src/base or bin/base
build multichat strata-poly poly_mmvq_groups_test moe_uses_bench poly_cpu_x4_test
publish_stage unit running "kernel tests"
{
    echo "== poly_mmvq_groups_test --bench"; $PB/bin/multichat/poly_mmvq_groups_test --bench; echo "rc=$?"
    echo "== poly_cpu_x4_test"; $PB/bin/multichat/poly_cpu_x4_test | tail -4; echo "rc=${PIPESTATUS[0]}"
    for isa in avx2 native; do for k in 4 16 64; do echo "== moe_uses_bench --experts $k --gu IQ4_XS --down Q4_K (isa $isa)"
        env $([ $isa = avx2 ] && echo STRATA_FORCE_ISA=avx2 || true) $PB/bin/multichat/moe_uses_bench --experts $k --gu IQ4_XS --down Q4_K --pool-mb 1024 | tail -7; done; done
    lscpu | grep -E "Model name|^CPU\(s\)|L3" || true
    g++ -O2 -mavx2 -pthread /content/mem_read_bw.cpp -o $PB/mem_read_bw && $PB/mem_read_bw "$(nproc)" 2048
} > $PB/mc_unit.txt 2>&1 || true
cat $PB/mc_unit.txt
publish_stage arms running "$PHASE arms"
python3 /content/poly_multichat_check.py --phase "$PHASE"
publish_stage done succeeded "$PHASE"
