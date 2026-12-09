#!/bin/bash
# Pool GPU job: measured verdict on Looped-Qwen4 prefill-only (E7) on PolyStrata 34a6698.
# Runs on Colab L4 (no GCP spend):
#   1. Dec 5 E7 reproduction (40-task Direct + <think> + 14.8K prefill + partial-cache 3070-sim diagnostic)
#   2. Pinned 32x512 KLD gate (same-backend PolyStrata Q8_0 + base_t1 + PPL) + 16K 1-by-1 decode NLL/KLD
#   3. 8 weakest daily-work tasks (0,1,6,10,14,19,22,23) on PolyStrata serve/server.py
set -euo pipefail
source /content/lib_job.sh

LP=/content/lp; export LP
M=$LP/model
M_Q8=$LP/model_q8
OUT=/content/pb/logs; export VERDICT_OUT=$OUT
mkdir -p $LP/bin $LP/src $M $M_Q8 $OUT

for f in obl-iq4.eprof latest_launch.json latest_engine.py eval_suite.py datasets.json \
         obl-iq4-prefill-request.json loop_t2_prefolded.bin kld_tokens_32x512.bin \
         loop_prefill_eval.py daily_tasks_8.jsonl; do
    [ -f "/content/$f" ] && cp -f "/content/$f" "$LP/"
done
rm -rf $LP/tokenizer && mkdir -p $LP/tokenizer && tar -xzf /content/tokenizer.tar.gz -C $LP/tokenizer

export CCACHE_DIR=/content/ccache CCACHE_BASEDIR=$LP/src CCACHE_NOHASHDIR=1 CCACHE_MAXSIZE=20G CCACHE_SLOPPINESS=pch_defines,time_macros
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader || true
echo "cpus $(nproc)"; free -g | head -2; df -h /content | tail -1

# Upfront preflight before any multi-GB download or build
command -v python3 nvidia-smi tar sha256sum cmake >/dev/null || { echo "FATAL: preflight: missing python3/nvidia-smi/tar/sha256sum/cmake"; exit 1; }
FREE_GB_INIT=$(df -BG --output=avail /content | tail -1 | tr -dc 0-9)
[ -f $M/verified ] || [ "$FREE_GB_INIT" -ge 48 ] || { echo "FATAL: preflight: ${FREE_GB_INIT} GB free, need >= 48 GB"; exit 1; }

# Verify loop sidecar sha256
GOT_LOOP=$(sha256sum $LP/loop_t2_prefolded.bin | awk '{print toupper($1)}')
[ "$GOT_LOOP" = "484C40D81BE8428D0CDF51CC1A76E284A1111586B506901AC68DDB399FC7D86F" ] \
    || { echo "FATAL: loop_t2_prefolded.bin sha mismatch: $GOT_LOOP"; exit 1; }

S1=$M/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf
S2=$M/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00002-of-00002.gguf
Q8=$M_Q8/Qwen4-35B-A3B-OBLITERATED-Q8_0.gguf
export LP_MODEL=$S1
export Q8_MODEL=$Q8

download_iq4() {
    fetch_pinned q8_ple_shard2 "$S2"
    fetch_pinned obl_iq4_shard1 "$S1"
    touch $M/verified
}
DL_PID=
[ -f $M/verified ] || { download_iq4 > $OUT/download_iq4.log 2>&1 & DL_PID=$!; }

{ command -v ninja && command -v ccache; } >/dev/null || { apt-get -qq update && apt-get -qq install -y ccache ninja-build >/dev/null; }
pip_ensure "huggingface_hub[hf_xet]" numpy regex jinja2 > $OUT/pip.log 2>&1 || cat $OUT/pip.log

# Build strata-poly AND poly_logits_dump from staged 34a6698
ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
rm -rf $LP/src && mkdir -p $LP/src && tar -xzf /content/poly_src.tar.gz -C $LP/src
if [ "$ARCH" -lt 80 ]; then
    echo "sm_$ARCH < sm_80: guarding unused opt-in mma16816 (STRATA_QSA_TC) for Turing compilation"
    python3 - <<'PY'
from pathlib import Path
p = Path("/content/lp/src/engine/src/poly/qwen4.cu")
s = p.read_text(encoding="utf-8")
old = '''__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
    // rows 8-15 of A are zero (8 query heads)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}'''
new = '''__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // rows 8-15 of A are zero (8 query heads)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
#else
    (void) d; (void) a0; (void) a2; (void) b0; (void) b1;
    __trap();
#endif
}'''
assert old in s, "mma16816 not found in qwen4.cu"
p.write_text(s.replace(old, new, 1), encoding="utf-8")
PY
fi
publish_stage build running "$(cat /content/poly_commit.txt) sm_$ARCH"
t0=$SECONDS
cmake -S $LP/src/engine -B $LP/src/engine/build -G Ninja $POLY_CMAKE_FLAGS "-DCMAKE_CUDA_ARCHITECTURES=$ARCH" \
    -DSTRATA_BUILD_TESTS=OFF \
    -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
    > $OUT/cmake.log 2>&1 || { tail -30 $OUT/cmake.log; exit 1; }
grep -q -- "-O[23]" $LP/src/engine/build/CMakeCache.txt || { echo "FATAL: Release flags missing"; exit 1; }
cmake --build $LP/src/engine/build -j "$(nproc)" --target strata-poly poly_logits_dump > $OUT/build.log 2>&1 \
    || { grep -m20 -B2 -A8 "error" $OUT/build.log; exit 1; }
cp -f $LP/src/engine/build/strata-poly $LP/src/engine/build/poly_logits_dump $LP/bin/
echo "built strata-poly + poly_logits_dump ($(cat /content/poly_commit.txt)) for sm_$ARCH in $((SECONDS - t0)) s"

# Build second binary with the 2-file reads_by_layer() + read_groups() draft_ fix (incremental ccache ~15s)
# so partial-cache GPUs (T4 / RTX 3070) can prove both the 34a6698 bug and real prefill-only looping on >2K prompts
python3 - <<'PY'
from pathlib import Path
q4h = Path("/content/lp/src/engine/src/poly/qwen4.hpp")
s = q4h.read_text(encoding="utf-8")
old_q = "bool reads_by_layer() const override { return true; }"
new_q = "bool reads_by_layer() const override { return !loop_enabled_; }"
assert old_q in s, "qwen4.hpp reads_by_layer not found"
q4h.write_text(s.replace(old_q, new_q, 1), encoding="utf-8")

eng = Path("/content/lp/src/engine/src/poly/engine.cpp")
e = eng.read_text(encoding="utf-8")
old_g = "const bool groups = carry_rows() > 0 && n_co == 0 && !next_ && !draft_ && stage_wide_ > stage_narrow_;"
new_g = "const bool groups = carry_rows() > 0 && n_co == 0 && !next_ && stage_wide_ > stage_narrow_;"
assert old_g in e, "engine.cpp groups line not found"
e = e.replace(old_g, new_g, 1)

old_after = """            for (int c = c0; c < c1; ++c) {   // what no run is for: a layer behind the model's"""
new_after = """            if (draft_) {
                for (int c = c0; c < c1; ++c) {
                    const Call& call = calls_[(size_t) c];
                    r_ = rows_of(c);
                    pos_ = call.pos;
                    tok_ = call.tok;
                    read_more_chunks_ = (c + 1 < n_calls);
                    if (draft_h_from_residual()) {
                        const size_t dh = (size_t) draft_h_floats();
                        ck(cudaMemcpyAsync(hn_ + dh, r_, (size_t) call.m * dh * sizeof(float),
                                           cudaMemcpyDeviceToDevice, cs(st_)), "draft");
                    } else {
                        output_rows(0, call.m, hn_ + n_embd_);
                    }
                    draft_rows(call.tok, ahead_pos_ == pos_ && call.tok[0] == ahead_tok_ ? 1 : 0, call.m);
                    ++read_draft_calls_;
                    read_more_chunks_ = false;
                }
            }
            for (int c = c0; c < c1; ++c) {   // what no run is for: a layer behind the model's"""
assert old_after in e, "engine.cpp read_groups tail not found"
e = e.replace(old_after, new_after, 1)
eng.write_text(e, encoding="utf-8")
print("Applied reads_by_layer + read_groups draft_ patch cleanly")
PY
t1=$SECONDS
cmake --build $LP/src/engine/build -j "$(nproc)" --target strata-poly > $OUT/build_patched.log 2>&1 \
    || { grep -m20 -B2 -A8 "error" $OUT/build_patched.log; exit 1; }
cp -f $LP/src/engine/build/strata-poly $LP/bin/strata-poly-patched
echo "built strata-poly-patched in $((SECONDS - t1)) s"

if [ -n "$DL_PID" ]; then wait $DL_PID || { tail -40 $OUT/download_iq4.log; exit 1; }; fi
[ -f $M/verified ] || { tail -40 $OUT/download_iq4.log; exit 1; }
ls -lh $M

# Start Q8_0 download in background during Stage 1 (diag_15k) so it's ready for Stage 2 (kld)
FREE_GB=$(df -BG --output=avail /content | tail -1 | tr -dc 0-9)
Q8_PID=
if [ "${SKIP_Q8:-0}" != "1" ] && [ "$FREE_GB" -ge 80 ]; then
    echo "Disk free ${FREE_GB} GB: downloading Q8_0 in background during Stage 1..."
    fetch_pinned obl_q8 "$Q8" > $OUT/download_q8.log 2>&1 &
    Q8_PID=$!
else
    echo "Skipping Q8_0 download (FREE_GB=$FREE_GB, SKIP_Q8=${SKIP_Q8:-0})"
fi

publish_stage diag_15k running "14.8K diag (34a6698 bug + patched)"
python3 $LP/loop_prefill_eval.py --stages diag_15k

if [ -n "$Q8_PID" ]; then
    echo "Waiting for Q8_0 download..."
    if ! wait $Q8_PID; then
        echo "WARNING: Q8_0 download failed; proceeding without Q8_0 reference"
        tail -20 $OUT/download_q8.log || true
        rm -f "$Q8"
    fi
fi

publish_stage kld running "32x512 KLD + 16K 1-by-1 decode"
python3 $LP/loop_prefill_eval.py --stages kld

publish_stage repro_direct running "Dec 5 E7 40-task Direct"
python3 $LP/loop_prefill_eval.py --stages repro_direct

publish_stage repro_think running "Dec 5 E7 40-task <think>"
python3 $LP/loop_prefill_eval.py --stages repro_think

publish_stage daily8 running "8 weakest daily-work tasks"
python3 $LP/loop_prefill_eval.py --stages daily8

# Clean up transient daily tasks file on VM
rm -f /content/daily_tasks_8.jsonl $LP/daily_tasks_8.jsonl
publish_stage done succeeded "loop_prefill_verdict"
