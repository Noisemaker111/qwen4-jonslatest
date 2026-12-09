"""Decode speed of a strata-poly build on a big Colab card (H100/A100), every routed expert in VRAM, no CPU experts.
Run by job_poly_branch_check.sh PHASE=speed.

1. `ref`: plain greedy one-shot answer of N tokens to the decode_probe fixture prompt (bench/logs/obl-iq4-prefill-
   request.json, 14,821 tokens); its tokens become the forced answer.
2. `plain` and `dflash2`: the same prompt, made to write exactly that answer (--follow), so both decode the same text.
3. `batch3`: --serve --batch 3, three different short chats at once (BGEN, prompts_3chat.txt), greedy, N tokens each; total tok/s over the window
   from the first token to the last BDONE.
Writes /content/pb/speed.json.  Card-specific numbers: never 3070 numbers.
"""
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import latest_engine  # tools/latest_engine.py, staged next to this script

PB = Path(os.environ.get("PB", "/content/pb"))
MODEL = PB / "model/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf"
EXE = Path(os.environ.get("SPEED_EXE", str(PB / "bin/speed/strata-poly")))
N = int(os.environ.get("SPEED_TOKENS", "1024"))
# latest's resolved launch, staged by colab/poly_branch_check_prep.py (tools/latest_engine.py: the gateway's args/env)
LATEST = latest_engine.load_record(PB / "latest_launch.json")
ENV = {**os.environ, **LATEST["env"], "STRATA_LOAD_PROFILE": "1"}
DF2_ENV = {"STRATA_POLY_DF2_QUANT": "q4_0", "STRATA_POLY_DF2_CB_Q4": "1"}


def latest_args(prof, serve):
    """Latest's exact args on this VM's model, cores and a 32K context; a one-shot run drops --serve and the slots."""
    return latest_engine.shape(LATEST["args"], model=MODEL, expert_profile=prof,
                               without=() if serve else ("--serve", *latest_engine.SOLO_DROP),
                               extra=["--max-context", "32768", "--threads", str(min(12, os.cpu_count() or 12))])


STATS = re.compile(r"prompt (\d+) tokens ([\d.]+) tok/s, generated (\d+) tokens ([\d.]+) tok/s \((\w+)\); experts from "
                   r"VRAM ([\d.]+)%, CPU experts ([\d.]+) ms/token.*?(\d+) of (\d+) guessed tokens right")
IN_VRAM = re.compile(r"(\d+) of (\d+) routed experts in VRAM")


def once(name, extra, env_add, follow=None):
    prof = PB / f"speed_{name}.eprof"
    shutil.copyfile(PB / "obl-iq4.eprof", prof)
    cmd = [str(EXE)] + latest_engine.override(latest_args(prof, False), extra) + [
        "--tokens", f"@{PB / 'fixture.ids'}", "--max-new", str(N)]
    if follow:
        cmd += ["--follow", f"@{follow}"]
    log = PB / f"speed_{name}.log"
    t0 = time.perf_counter()
    with log.open("w") as lf:
        out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=lf, text=True, env={**ENV, **env_add}).stdout
    text = log.read_text(errors="replace")
    r = {"arm": name, "cmd": " ".join(cmd), "wall_s": round(time.perf_counter() - t0, 1)}
    r["ids"] = [int(x) for x in out.strip().split(",") if x.strip()]
    m = STATS.search(text)
    if m:
        r.update(prompt_tok_s=float(m[2]), generated=int(m[3]), decode_tok_s=float(m[4]), vram_hit_pct=float(m[6]),
                 cpu_expert_ms_tok=float(m[7]), guessed_right=int(m[8]), guessed=int(m[9]))
    v = IN_VRAM.search(text)
    if v:
        r["experts_in_vram"] = f"{v[1]} of {v[2]}"
    if not m:
        r["log_tail"] = text[-2500:]
    print(f"[{time.strftime('%T')}] {name}: " + json.dumps({k: v for k, v in r.items() if k not in ('ids', 'cmd')}),
          flush=True)
    return r


def batch3(prompts):
    prof = PB / "speed_batch3.eprof"
    shutil.copyfile(PB / "obl-iq4.eprof", prof)
    cmd = [str(EXE)] + latest_engine.override(latest_args(prof, True), ["--batch", "3", "--window", "4", "--lookup", "3"])
    log = PB / "speed_batch3.log"
    r = {"arm": "batch3", "cmd": " ".join(cmd)}
    with log.open("w") as lf:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf, text=True, env=ENV,
                             bufsize=1)
        for line in p.stdout:
            if line.startswith("READY"):
                break
        t_send = time.perf_counter()
        for i, ids in enumerate(prompts):
            p.stdin.write(f"BGEN {i} {N} temperature=0 {ids}\n")
        p.stdin.flush()
        counts, first, done = [0, 0, 0], None, set()
        for line in p.stdout:
            f = line.split()
            if not f:
                continue
            if f[0] == "BT":
                first = first or time.perf_counter()
                counts[int(f[1])] += 1
            elif f[0] == "BDONE":
                done.add(int(f[1]))
                if len(done) == 3:
                    break
            elif f[0] == "ERR":
                r["error"] = line.strip()
                break
        t_end = time.perf_counter()
        p.stdin.write("QUIT\n"); p.stdin.flush()
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
    r.update(tokens=counts, first_token_s=round((first or t_end) - t_send, 2), window_s=round(t_end - (first or t_end), 2))
    r["total_tok_s"] = round(sum(counts) / r["window_s"], 1) if r["window_s"] > 0 else None
    print(f"[{time.strftime('%T')}] batch3: " + json.dumps({k: v for k, v in r.items() if k != 'cmd'}), flush=True)
    return r


def main():
    fixture = json.loads((PB / "obl-iq4-prefill-request.json").read_text())["tokens"]
    (PB / "fixture.ids").write_text(",".join(map(str, fixture)))
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip()
    res = {"gpu": gpu, "tokens": N, "exe": str(EXE), "arms": []}
    out = PB / "speed.json"
    ref = once("ref", ["--window", "1", "--lookup", "0", "--no-draft"], {})
    res["arms"].append(ref)
    ans = PB / "answer.ids"
    ans.write_text(",".join(map(str, ref["ids"])))
    for name, extra, env in (
        ("plain", ["--window", "1", "--lookup", "0", "--no-draft"], {}),
        ("mtp_w4_lookup3", ["--window", "4", "--lookup", "3"], {}),
        ("dflash2", ["--dflash2", str(PB / "dflash2"), "--window", "8"], DF2_ENV),
    ):
        r = once(name, extra, env, follow=ans)
        r["same_text"] = r["ids"] == ref["ids"]
        res["arms"].append(r)
        out.write_text(json.dumps(res, indent=1))
    short = (PB / "prompts_3chat.txt").read_text().strip().splitlines()
    res["arms"].append(batch3(short))
    for a in res["arms"]:
        a.pop("ids", None)
    out.write_text(json.dumps(res, indent=1))
    by = {a["arm"]: a for a in res["arms"]}
    print(f"{gpu} tok/s: plain {by['plain'].get('decode_tok_s')} / DFlash2 {by['dflash2'].get('decode_tok_s')} / "
          f"3-chat total {by['batch3'].get('total_tok_s')} (MTP w4 {by['mtp_w4_lookup3'].get('decode_tok_s')})",
          flush=True)


if __name__ == "__main__":
    main()
