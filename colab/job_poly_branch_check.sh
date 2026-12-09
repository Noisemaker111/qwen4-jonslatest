#!/bin/bash
# Colab GPU job (L4 = sm_89, nearest to the RTX 3070's sm_86): build PolyStrata for Linux + CUDA (sm_86;89, one shared
# ccache) at latest commit and every queued opt/* branch, download latest OBLITERATED UD-IQ4_XS + Q8_0 PLE
# on the VM, and check greedy tokens flag-off vs flag-on with colab/poly_branch_check.py.
#   PHASE=smoke   build latest tree only and decode both fixed prompts once (smallest run first)
#   PHASE=wave    the whole check of the trees in diffs/trees.txt: build all, unit tests, pinned greedy parity of
#                 every tree vs latest, --check-batch K=2,3,4 (with and without --batch-mtp), then the speed A/B
#   PHASE=klab    kernel lab, minutes a try: every tree builds poly_i8m_bench only (shard 1 alone downloads), the int8
#                 product bench interleaved with hashes, memcheck, NCU=1 adds Nsight Compute sections (ARCHS=89 on an L4)
#   PHASE=kernel  a bit-exact kernel branch (tree `k`) vs latest: int8 product bench + hashes, compute-sanitizer,
#                 frozen logits sha/KLD, pinned parity, --check-batch of k, speed A/B, CUDA error/Xid scan
#                 (colab/trackk_run.sh runs it under `compute run --need gpu`)
#   PHASE=build   only build every tree into the Drive prebuilt cache (no model; runs on a GPU-less CPU VM)
#   PHASE=all     build every tree, run the branches' unit tests/benches, then every non-merged arm
#   PHASE=merged  (re)build the merged tree (send a fresh diffs/merged.diff) and run its arms
#   PHASE=ab      speed A/B x3 of the built trees (unpinned latest config, forced tokens) + host RAM/PCIe numbers
#   PHASE=speedbuild  on the L4: cross-build SPEED_TREE (default merged) for sm_90 -> /content/pb/speed_bin.tar.gz
#   PHASE=speed   on an H100/A100: speed_bin.tar.gz packed alongside; colab/poly_speed.py decode tok/s, all experts
#                 in VRAM (plain / MTP / DFlash2 on 1,024 forced tokens, --batch 3 three chats)
# Files packed alongside: base.tar.gz (`git -c core.autocrlf=false archive d20ad2a engine`: LF, as the diffs are; the PC's PolyStrata clone is shallow, so no
# bundle), diffs.tar of diffs/<tree>.diff (`git diff --binary d20ad2a <sha> -- engine`), prompt_{short,long}.txt (token ids),
# obl-iq4.eprof, latest_launch.json + latest_engine.py (latest's exact args/env), poly_branch_check.py.  Results: /content/pb/results.json,
# /content/pb/unit.txt.  Timings are L4 timings, never 3070 timings.
set -euo pipefail
source /content/lib_job.sh
PHASE="${PHASE:-smoke}"
PB=/content/pb; export PB
mkdir -p $PB/bin $PB/src $PB/model $PB/dflash2 $PB/logs
# diffs come as diffs.tar so pack-run's line-ending pass never touches patch bytes
[ -f /content/diffs.tar ] && tar -xf /content/diffs.tar -C /content
cp -f /content/prompt_short.txt /content/prompt_long.txt /content/prompt_check_batch.txt /content/obl-iq4.eprof /content/latest_launch.json $PB/

# tree -> commit, for the record; the tree itself is base.tar.gz + diffs/<tree>.diff. diffs/trees.txt (written by
# colab/poly_branch_check_prep.py) lists the wave under test, base first.
declare -A TREES=()
WAVE=()
while read -r n c; do [ -n "$n" ] && { TREES[$n]=$c; [ "$n" = base ] || WAVE+=("$n"); }; done < /content/diffs/trees.txt
# every tree builds the same test set: a test the tree lacks is skipped, one it changed runs against its own code
WAVE_TESTS="${WAVE_TESTS:-poly_basinkv_test poly_fattn_test poly_qwen4_test poly_cpu_x4_test moe_uses_bench poly_i8m_bench}"
declare -A TESTS=([merged]="$WAVE_TESTS")

publish_stage setup running "tools"   # ccache + ninja come with the first build that misses the prebuilt cache
pip -q install "huggingface_hub[hf_xet]" gguf >/dev/null 2>&1 || true
export CCACHE_DIR=/content/ccache CCACHE_BASEDIR=$PB/src CCACHE_NOHASHDIR=1 CCACHE_MAXSIZE=20G CCACHE_SLOPPINESS=pch_defines,time_macros
[ "$PHASE" = build ] && cuda_toolkit_ensure
nvcc --version | tail -2; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true; nproc; free -g | head -2
# On a card other than the L4 (the pool's A100/H100 when L4 is refused) build its own arch too, or nothing would run here.
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d . || true)
if [ -z "${ARCHS:-}" ] && [ -n "$CAP" ]; then
    if [ "$PHASE" = klab ]; then export ARCHS=$CAP   # the lab times this card only: one arch builds faster
    elif [[ ";86;89;" != *";$CAP;"* ]]; then export ARCHS="86;89;$CAP"; fi
    echo "ARCHS=${ARCHS:-86;89}"
fi

# --- model download on the VM (never from the PC) ---
SHARD1=$PB/model/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf
SHARD2=$PB/model/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00002-of-00002.gguf
download() {
    # The real latest pair, by sha256 (Drive prebuilt cache, else pinned HF): shard 1 = OBLITERATED UD-IQ4_XS
    # (PersonneAdmin's mirror, byte-identical to the PC latest), shard 2 = Unsloth's Q8_0 shard 2 = the Q8_0 PLE whose
    # PLE tensor sha256 3d2a20b504be matched the PC latest's (checked 2026-12-06; the whole-file pin implies it now).
    fetch_pinned obl_iq4_shard1 $SHARD1
    fetch_pinned q8_ple_shard2 $SHARD2
    [ -f $PB/dflash2/model.safetensors ] || fetch_pinned dflash2_radix $PB/dflash2/model.safetensors
    [ -f $PB/dflash2/config.json ] || HF_HUB_DISABLE_PROGRESS_BARS=1 hf download RadixArk/Qwen4-35B-A3B-Dflash2 config.json \
        --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 --local-dir $PB/dflash2 >/dev/null
    touch $PB/model/verified
}
DL_PID=
if [ "$PHASE" = klab ]; then   # the int8 product bench needs one layer of shard 1 only
    fetch_pinned obl_iq4_shard1 $SHARD1 > $PB/logs/download.log 2>&1 & DL_PID=$!
elif [ ! -f $PB/model/verified ] && [ "$PHASE" != build ]; then download > $PB/logs/download.log 2>&1 & DL_PID=$!; fi

# --- builds: one worktree per tree, one shared ccache ---
build() {  # build NAME [targets...]
    local n=$1; shift; local d=$PB/src/$n key
    key=$( (echo patched-v2; cat /content/base.tar.gz $([ $n = base ] || echo /content/diffs/$n.diff)) | sha256sum | cut -c1-16)
    # someone built this exact tree + recipe before: restore the binaries from Drive (colab/prebuilt.py)
    if poly_cached_get $PB/bin/$n${BSUF:-} "$key" "${ARCHS:-86;89}" "$@"; then
        echo "$n ${TREES[$n]} restored from the prebuilt cache: $*" | tee -a $PB/logs/build_times.txt; return 0; fi
    poly_ccache_restore; touch $PB/logs/.compiled
    if [ -d $d ] && [ "$(cat $d/.tree_key 2>/dev/null)" != "$key" ]; then rm -rf $d; fi
    if [ ! -d $d ]; then
        mkdir -p $d && tar -xzf /content/base.tar.gz -C $d
        # own repo per tree: a `git apply` under some other repo's work tree silently skips every path
        if [ "$n" != base ]; then
            (cd $d && git init -q . && git apply --binary --verbose /content/diffs/$n.diff 2>&1 | grep -c '^Applied patch' \
                | xargs -I{} echo "$n: {} files patched") || return 1
            [ "$(cd $d && git apply --binary --reverse --check /content/diffs/$n.diff && echo ok)" = ok ] \
                || { echo "$n: diff did not apply"; return 1; }
        fi
        echo "$key" > $d/.tree_key
    fi
    publish_stage "build_$n" running "${TREES[$n]} $key"
    local t0=$SECONDS bd=$d/engine/build${BSUF:-} out=$PB/bin/$n${BSUF:-}
    cmake -S $d/engine -B $bd -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
        -DSTRATA_BUILD_POLY=ON -DSTRATA_BUILD_TESTS=ON -DSTRATA_Q6K_EXPERTS=ON "-DCMAKE_CUDA_ARCHITECTURES=${ARCHS:-86;89}" \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
        > $PB/logs/cmake_$n.log 2>&1 || { tail -30 $PB/logs/cmake_$n.log; rm -rf $bd; return 1; }
    # a configure that once ran without a C++ compiler caches empty Release flags, and later builds come out at -O0
    # (2026-12-07 GCP L4: base decoded 18 vs 63 tok/s): such a cache is refused, and the next build starts clean
    grep -q '^CMAKE_CXX_FLAGS_RELEASE:STRING=.*-O' $bd/CMakeCache.txt || { echo "$n: CMake cache has no -O flags"; rm -rf $bd; return 1; }
    # the engine first, so a test target that will not build never costs the arms their binary
    cmake --build $bd -j "$(nproc)" --target "$1" > $PB/logs/build_$n.log 2>&1 \
        || { grep -m20 -B2 -A8 "error" $PB/logs/build_$n.log; return 1; }
    [ $# -gt 1 ] && { cmake --build $bd -j "$(nproc)" --target "${@:2}" >> $PB/logs/build_$n.log 2>&1 \
        || grep -m10 -B2 -A8 "error" $PB/logs/build_$n.log; }
    mkdir -p $out
    for t in "$@"; do cp -f $bd/$t $out/ 2>/dev/null || find $bd -name $t -type f -exec cp -f {} $out/ \; ; done
    echo "$n ${TREES[$n]} built in $((SECONDS - t0)) s: $*" | tee -a $PB/logs/build_times.txt
    poly_cached_put $out "$key" "${ARCHS:-86;89}" "$@"
    ccache -s 2>/dev/null | grep -iE "hit|miss" | head -3 || true
}

wait_model() {
    [ -f $PB/model/verified ] && return 0
    publish_stage download running "waiting for model"
    wait $DL_PID || { cat $PB/logs/download.log; return 1; }
    [ -f $PB/model/verified ] || { cat $PB/logs/download.log; return 1; }
    cat $PB/logs/download.log
}

if [ "$PHASE" = smoke ]; then
    build base strata-poly
    wait_model
    publish_stage smoke running "base decode"
    python3 /content/poly_branch_check.py --phase smoke
elif [ "$PHASE" = build ]; then  # prebuild every tree into the Drive cache (any VM, GPU-less included), no model
    build base strata-poly
    for n in avx2 ddtree pool; do (build $n strata-poly ${TESTS[$n]:-} || echo "BUILD FAILED: $n") & done; wait
    build tcbench0 poly_prefill_gemm_bench || echo "BUILD FAILED: tcbench0"
elif [ "$PHASE" = wave ]; then
    build base strata-poly $WAVE_TESTS || build base strata-poly
    # three at a time over the shared ccache; a tree that fails to build is a result, not the end of the job
    for n in "${WAVE[@]}"; do (build $n strata-poly $WAVE_TESTS || echo "BUILD FAILED: $n") & done; wait
    for n in base "${WAVE[@]}"; do [ -x $PB/bin/$n/strata-poly ] || echo "PREFLIGHT: no $n/strata-poly"; done
    publish_stage unit running "unit tests"
    {
        for n in base "${WAVE[@]}"; do for t in $WAVE_TESTS; do
            [ -x $PB/bin/$n/$t ] || continue
            echo "== $n $t"; timeout 600 $PB/bin/$n/$t 2>&1 | tail -6; echo "rc=${PIPESTATUS[0]}"
        done; done
    } > $PB/unit.txt 2>&1 || true
    grep -E "^== |^rc=" $PB/unit.txt | paste - - || true
    milestone unit_wave unit $PB/unit.txt || true
    wait_model
    publish_stage arms running "parity arms"
    # WAVE_ARMS: only these arms, added to the results already on the VM (a rerun after a fix)
    if [ -n "${WAVE_ARMS:-}" ]; then python3 /content/poly_branch_check.py --only "$WAVE_ARMS"
    else rm -f $PB/results.json; python3 /content/poly_branch_check.py --phase wave; fi
    publish_stage check_batch running "--check-batch 2,3,4"
    python3 /content/poly_branch_check.py --check-batch "${CB_TREES:-base,bmtp,merged}" --out $PB/check_batch.json
    publish_stage ab running "speed A/B x${AB_REPS:-3}"
    python3 /content/poly_branch_check.py --ab "${AB_LIST:-base,pfo,pfs,pfs_nofa,solo,solo_x4,bmtp,merged,merged_nofa,merged_nofa_x4}" --out $PB/ab.json
    milestone results_wave results $PB/results.json $PB/check_batch.json $PB/ab.json $PB/unit.txt || true
elif [ "$PHASE" = kernel ]; then
    # A kernel branch (tree `k`) that must give latest's bits, before it may touch the 3070: build base + k, the int8
    # product bench on a real layer (colab/i8m_bench_inputs.py) base/k interleaved with every product's hash,
    # compute-sanitizer memcheck of k's kernels, frozen-expert logits base/base/k (sha + KLD), pinned greedy parity,
    # --check-batch 2,3,4 of k, the speed A/B, and CUDA errors / Xid lines from every log.
    KT="poly_i8m_bench poly_logits_dump"
    build base strata-poly $KT
    build k strata-poly $KT || { echo "BUILD FAILED: k"; exit 1; }
    wait_model
    publish_stage kbench running "int8 product bench"
    python3 /content/i8m_bench_inputs.py $SHARD1 $PB/i8m_in > $PB/kbench.txt 2>&1 || echo "INPUTS FAILED" >> $PB/kbench.txt
    for r in 1 2 3; do for n in base k; do
        echo "== $n rep $r" >> $PB/kbench.txt; rc=0; $PB/bin/$n/poly_i8m_bench $PB/i8m_in 50 >> $PB/kbench.txt 2>&1 || rc=$?; echo "rc=$rc" >> $PB/kbench.txt
    done; done
    SAN=$(command -v compute-sanitizer || ls /usr/local/cuda/bin/compute-sanitizer 2>/dev/null || true)
    if [ -n "$SAN" ]; then
        echo "== k memcheck" >> $PB/kbench.txt; rc=0; $SAN --tool memcheck --error-exitcode 9 $PB/bin/k/poly_i8m_bench $PB/i8m_in 1 >> $PB/kbench.txt 2>&1 || rc=$?; echo "rc=$rc" >> $PB/kbench.txt
    else echo "== no compute-sanitizer" >> $PB/kbench.txt; fi
    cat $PB/kbench.txt
    publish_stage logits running "frozen logits base/base/k"
    python3 /content/poly_branch_check.py --logits base,base,k --out $PB/logits.json || echo "LOGITS FAILED"
    publish_stage arms running "parity arms"
    rm -f $PB/results.json; python3 /content/poly_branch_check.py --phase kernel || echo "ARMS FAILED"
    publish_stage check_batch running "--check-batch 2,3,4"
    python3 /content/poly_branch_check.py --check-batch "${CB_TREES:-k}" --out $PB/check_batch.json || echo "CHECK-BATCH FAILED"
    publish_stage ab running "speed A/B x${AB_REPS:-3}"
    python3 /content/poly_branch_check.py --ab "${AB_LIST:-base,k}" --out $PB/ab.json || echo "AB FAILED"
    { echo "== CUDA errors in logs"; grep -rIl -i -E "cuda error|illegal (memory|address|instruction)|unspecified launch|Xid" \
          $PB/arm_logs $PB/cb_logs $PB/ab_logs $PB/logits $PB/kbench.txt 2>/dev/null || echo none
      echo "== dmesg Xid"; (dmesg 2>/dev/null || echo "dmesg not readable") | grep -i xid || echo none; } > $PB/xid.txt
    cat $PB/xid.txt
elif [ "$PHASE" = klab ]; then
    # Kernel lab: every tree in diffs/trees.txt builds poly_i8m_bench only; the int8 product bench on a real layer,
    # trees interleaved KLAB_REPS times with every product's hash (equal hash = the same bits as base), memcheck of each
    # non-base tree, and with NCU=1 Nsight Compute's sections for each tree's product kernels (logs/ncu_<tree>.txt).
    for n in base "${WAVE[@]}"; do build $n poly_i8m_bench || echo "BUILD FAILED: $n"; done
    wait $DL_PID || { cat $PB/logs/download.log; exit 1; }
    python3 /content/i8m_bench_inputs.py $SHARD1 $PB/i8m_in > $PB/kbench.txt 2>&1 || echo "INPUTS FAILED" >> $PB/kbench.txt
    # arms: every tree as built, plus KLAB_ENV_ARMS "name|tree|K=V,..." (a tree with an environment switch)
    ARMS=(); for n in base "${WAVE[@]}"; do ARMS+=("$n|$n|"); done
    IFS=, read -ra XARMS <<< "${KLAB_ENV_ARMS:-}"; for x in "${XARMS[@]}"; do [ -n "$x" ] && ARMS+=("$x"); done
    for r in $(seq ${KLAB_REPS:-3}); do for x in "${ARMS[@]}"; do
        IFS='|' read -r an at ae <<< "$x"
        [ -x $PB/bin/$at/poly_i8m_bench ] || continue
        echo "== $an rep $r" >> $PB/kbench.txt; rc=0; env $ae $PB/bin/$at/poly_i8m_bench $PB/i8m_in 50 >> $PB/kbench.txt 2>&1 || rc=$?; echo "rc=$rc" >> $PB/kbench.txt
    done; done
    SAN=$(command -v compute-sanitizer || ls /usr/local/cuda/bin/compute-sanitizer 2>/dev/null || true)
    for n in "${WAVE[@]}"; do
        [ -n "$SAN" ] && [ -x $PB/bin/$n/poly_i8m_bench ] || continue
        echo "== $n memcheck" >> $PB/kbench.txt; rc=0; $SAN --tool memcheck --error-exitcode 9 $PB/bin/$n/poly_i8m_bench $PB/i8m_in 1 >> $PB/kbench.txt 2>&1 || rc=$?; echo "rc=$rc" >> $PB/kbench.txt
    done
    cat $PB/kbench.txt
    if [ "${NCU:-0}" = 1 ]; then
        NCUB=$(command -v ncu || ls /usr/local/cuda/bin/ncu 2>/dev/null || true)
        for x in "${ARMS[@]}"; do
            IFS='|' read -r n at ae <<< "$x"
            [ -n "$NCUB" ] && [ -x $PB/bin/$at/poly_i8m_bench ] || { echo "no ncu or no $n bench"; continue; }
            # the full set for every int8 product kernel the bench runs once (reps 1: a warm launch and a timed one for
            # each of the 7 products, 26 launches): pipe use (tensor/FMA/ALU/XU), stall reasons, shared-memory bank
            # conflicts, L2/DRAM bytes, source hot spots. The report comes back as logs/ncu_<arm>.ncu-rep (open it in
            # Nsight Compute) and as text in logs/ncu_<arm>.txt.
            env $ae $NCUB -k regex:i8m_kernel --launch-count ${NCU_LAUNCHES:-26} --set full --import-source yes \
                -f -o $PB/logs/ncu_$n $PB/bin/$at/poly_i8m_bench $PB/i8m_in 1 > $PB/logs/ncu_${n}_run.txt 2>&1 \
                || { echo "ncu $n rc=$?"; tail -20 $PB/logs/ncu_${n}_run.txt; }
            [ -f $PB/logs/ncu_$n.ncu-rep ] && $NCUB -i $PB/logs/ncu_$n.ncu-rep --page details --print-details all \
                > $PB/logs/ncu_$n.txt 2>&1
            grep -E "i8m_kernel|Duration|Compute \(SM\) Throughput|Memory Throughput|DRAM Throughput|L2 Cache Throughput|Achieved Occupancy|Registers Per|Issue Slots Busy|Warp Cycles Per Issued|Bank Conflicts" $PB/logs/ncu_$n.txt | head -200
        done
    fi
elif [ "$PHASE" = det ]; then
    build base strata-poly
    wait_model
    publish_stage det running "determinism probes"
    rm -f $PB/results_det.json
    python3 /content/poly_branch_check.py --phase det --out $PB/results_det.json
elif [ "$PHASE" = all ]; then
    build base strata-poly
    # ccache makes a branch a few minutes (engine.cpp and what it changed); three at once share the 12 cores
    for n in avx2 ddtree pool; do (build $n strata-poly ${TESTS[$n]:-} || echo "BUILD FAILED: $n") & done; wait
    build tcbench0 poly_prefill_gemm_bench || echo "BUILD FAILED: tcbench0"
    for n in base avx2 ddtree pool; do [ -x $PB/bin/$n/strata-poly ] || { echo "PREFLIGHT: no $n/strata-poly"; exit 1; }; done
    publish_stage unit running "unit tests + gemm bench"
    {
        for t in poly_cpu_x4_test poly_hit_table_test poly_draft_tree_test suffix_drafter_test; do
            for n in avx2 ddtree; do [ -x $PB/bin/$n/$t ] && { echo "== $n $t"; $PB/bin/$n/$t 2>&1 | tail -5; echo "rc=${PIPESTATUS[0]}"; }; done
        done
        for n in tcbench0 pool; do [ -x $PB/bin/$n/poly_prefill_gemm_bench ] || { echo "== $n: no gemm bench"; continue; }
            echo "== $n poly_prefill_gemm_bench"; $PB/bin/$n/poly_prefill_gemm_bench --tokens 14800 --reps 5 2>&1 | tail -4; done
        [ -x $PB/bin/avx2/moe_uses_bench ] && { echo "== avx2 moe_uses_bench"; $PB/bin/avx2/moe_uses_bench 2>&1 | tail -12; }
    } > $PB/unit.txt 2>&1 || true
    cat $PB/unit.txt
    wait_model
    publish_stage arms running "branch arms"
    rm -f $PB/results.json
    python3 /content/poly_branch_check.py --phase all
elif [ "$PHASE" = merged ]; then
    build merged strata-poly ${TESTS[merged]}
    [ -x $PB/bin/merged/strata-poly ] || { echo "PREFLIGHT: no merged/strata-poly"; exit 1; }
    publish_stage unit_merged running "merged unit tests"
    {
        for t in poly_cpu_x4_test poly_hit_table_test poly_draft_tree_test suffix_drafter_test; do
            [ -x $PB/bin/merged/$t ] || { echo "== merged: no $t"; continue; }
            echo "== merged $t"; $PB/bin/merged/$t 2>&1 | tail -5; echo "rc=${PIPESTATUS[0]}"
        done
        [ -x $PB/bin/merged/poly_prefill_gemm_bench ] && { echo "== merged poly_prefill_gemm_bench"; $PB/bin/merged/poly_prefill_gemm_bench --tokens 14800 --reps 5 2>&1 | tail -4; }
    } > $PB/unit_merged.txt 2>&1 || true
    cat $PB/unit_merged.txt
    wait_model
    publish_stage arms_merged running "merged arms"
    python3 /content/poly_branch_check.py --phase merged
elif [ "$PHASE" = ab ]; then
    # speed A/B of the trees already built (PHASE=all / merged first: needs results.json's pinned base answer)
    publish_stage hostinfo running "host RAM and PCIe"
    {
        echo "== cpu"; lscpu | grep -E "Model name|^CPU\(s\)|Thread|Socket|L3"; grep -o -w -E "avx2|avx512f|avx512_vnni|avx_vnni" /proc/cpuinfo | sort | uniq -c
        echo "== ram"; free -g | head -2
        command -v sysbench >/dev/null || apt-get -qq install -y sysbench >/dev/null 2>&1 || true
        for t in 1 $(nproc); do echo "sysbench read $t threads:"; sysbench memory --memory-block-size=1M --memory-total-size=64G --memory-oper=read --threads=$t run 2>/dev/null | grep -E "MiB/sec"; done
        echo "== pcie"; nvidia-smi --query-gpu=pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.current,clocks.max.memory --format=csv
        python3 - <<'PY' || true
import torch, time
for pinned in (True, False):
    h = torch.empty(1 << 30, dtype=torch.uint8, pin_memory=pinned); d = torch.empty_like(h, device="cuda")
    for direction in ("h2d", "d2h"):
        src, dst = (h, d) if direction == "h2d" else (d, h)
        dst.copy_(src); torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(5): dst.copy_(src, non_blocking=pinned)
        torch.cuda.synchronize(); print(f"{direction} {'pinned' if pinned else 'pageable'}: {5 / (time.perf_counter() - t):.1f} GiB/s")
PY
    } > $PB/hostinfo.txt 2>&1
    cat $PB/hostinfo.txt
    publish_stage ab running "speed A/B x${AB_REPS:-3}"
    python3 /content/poly_branch_check.py --ab "${AB_LIST:-base,avx2,ddtree_off,hit_on,pool_off,pool_vres,pool_on1,pool_on16k,merged,merged_allon}" --out $PB/ab.json
elif [ "$PHASE" = speedbuild ]; then
    ARCHS=90 BSUF=90 build ${SPEED_TREE:-merged} strata-poly
    ldd $PB/bin/${SPEED_TREE:-merged}90/strata-poly | grep -v -E "^\s*(linux-vdso|/lib)" || true
    tar -czf $PB/speed_bin.tar.gz -C $PB/bin/${SPEED_TREE:-merged}90 strata-poly
    ls -la $PB/speed_bin.tar.gz
elif [ "$PHASE" = speed ]; then
    # a prebuilt sm_90 binary when packed (speedbuild), else build SPEED_TREE natively here while the model downloads
    if [ -f /content/speed_bin.tar.gz ]; then
        mkdir -p $PB/bin/speed && tar -xzf /content/speed_bin.tar.gz -C $PB/bin/speed
    else
        ARCHS="${SPEED_ARCHS:-90}" build ${SPEED_TREE:-merged} strata-poly
        mkdir -p $PB/bin/speed && cp -f $PB/bin/${SPEED_TREE:-merged}/strata-poly $PB/bin/speed/
    fi
    cp -f /content/obl-iq4-prefill-request.json /content/prompts_3chat.txt $PB/
    wait_model
    publish_stage speed running "decode tok/s"
    python3 /content/poly_speed.py
fi
if [ -f $PB/logs/.compiled ]; then rm -f $PB/logs/.compiled; poly_ccache_save; fi
publish_stage drive_sync running "waiting for prebuilt saves"
prebuilt_wait
[ "$PHASE" = wave ] && { milestone_wait || true; }
publish_stage done succeeded "$PHASE"
