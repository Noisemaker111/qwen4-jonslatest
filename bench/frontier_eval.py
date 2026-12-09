"""Frontier benchmarks from Qwen4-35B-A3B's card against any OpenAI-compatible endpoint (gateway, strata serve, VM).

  python bench/frontier_eval.py gpqa|aime25|aime26|lcb [--url http://127.0.0.1:11435] [--model qwen4-jonslatest]
         [--effort xhigh] [--parallel 3] [--limit N] [--max-tokens 32768] --out <dir>
  python bench/frontier_eval.py report <dir> [--push]          # summary table (+ telemetry hub with --push)
  python bench/frontier_eval.py loops <dir>                    # replay saved thinking through the server's loop check
  python bench/frontier_eval.py compare <dirA> <dirB>          # paired per-item counts, exact McNemar p, 95% CI
  python bench/frontier_eval.py recover <job.log|x.jsonl>... --out <dir>   # rebuild/merge <dir>/<bench>.jsonl

- gpqa: GPQA Diamond, all 198 (Wanfq/gpqa mirror of the gated Idavidrein/gpqa CSV, pinned revision), simple-evals
  prompt and answer letter, choices shuffled with random.Random(row index) so every run sees the same order.
- aime25 / aime26: MathArena's AIME 2025 / 2026 (30 each), integer answer from the last \\boxed{}.
- lcb: LiveCodeBench code_generation_lite release v6 file (test6.jsonl), pass@1 on public + private tests in a
  subprocess (stdin problems and LeetCode-style `class Solution` problems). `--since YYYY-MM-DD` narrows the window.
Results are one JSON line per item in <dir>/<bench>.jsonl; a rerun skips finished items (resume after a dropped VM).
An HTTP error from the server is that item's result (counted wrong, `finish` = http_<code>); a lost connection is not
recorded, so a resume retries it.
Each line keeps the whole answer and thinking (`content`, `reasoning`), so a miss can be read afterwards: `loops`
replays every saved thinking through PolyStrata's own repeated-passage check (`reasoning_repeat_coverage`, the one
`reasoning_loop_recovery` would act on) at the server's 512-token cadence and splits the hits by right/wrong answers.
It only measures; it changes nothing the model is asked or how it is served (Jon: loop recovery stays off).
Data downloads into <dir>/../data (never committed: GPQA asks that its questions stay out of public text).
Sampling defaults are the Qwen4-35B-A3B card's thinking-mode ones, sent explicitly on every request (temperature 1.0,
top_p 0.95, top_k 20, min_p 0, presence_penalty 0, repetition_penalty 1.0; card read 2026-12-09 — runs before that
used temperature 0.6, Qwen3's value). Every item gets its own seed (crc32 of `--seed-base` and its id), so two builds
see the same seed per item. `--echo` also prints each finished line as `@@REC <json>` on stdout: a pool VM has no
Drive, so the line reaches the PC in the job's live stream the moment it lands, and `recover` rebuilds the files.
A server error is kept as a row (`finish` = http_<code>) but `report` and `compare` never count it as a wrong answer:
it is listed for chasing, and `--redo-errors` reruns those items (the last row for an id wins).
"""
import argparse
import base64
import concurrent.futures as cf
import json
import os
import pickle
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

PINS = {
    "gpqa": ("Wanfq/gpqa", "gpqa_diamond.csv", None),
    "aime25": ("MathArena/aime_2025", "data/train-00000-of-00001.parquet", "c94da77eb22bbd6439e62a323bec18493a421302"),
    "aime26": ("MathArena/aime_2026", "data/train-00000-of-00001.parquet", "d61f486805306e6e6b5913504c07763a99e1b112"),
    "lcb": ("livecodebench/code_generation_lite", "test6.jsonl", None),
}
OFFICIAL = {"gpqa": ("GPQA Diamond", 86.9)}
OLD_CAP = 32768   # the max_tokens the 2026-12-06 runs used
TOTAL = {"gpqa": 198, "aime25": 30, "aime26": 30, "lcb": 175}   # items per full exam (lcb: release v6 file)
GPQA_PROMPT = ("Answer the following multiple choice question. The last line of your response should be of the following "
               "format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before "
               "answering.\n\n{q}\n\nA) {a}\nB) {b}\nC) {c}\nD) {d}")
MATH_PROMPT = "{q}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
LCB_STDIN = ("You will be given a question (problem specification) and will generate a correct Python program that "
             "matches the specification and passes all tests.\n\nQuestion: {q}\n\nRead the inputs from stdin, solve the "
             "problem and write the answer to stdout (do not directly test on the sample inputs). Enclose your code "
             "within delimiters as follows.\n```python\n# YOUR CODE HERE\n```")
LCB_FUNC = ("You will be given a question (problem specification) and will generate a correct Python program that "
            "matches the specification and passes all tests.\n\nQuestion: {q}\n\nYou will use the following starter code "
            "to write the solution to the problem and enclose your code within delimiters.\n```python\n{starter}\n```")


def fetch(bench, data_dir):
    from huggingface_hub import hf_hub_download
    repo, fname, rev = PINS[bench]
    return Path(hf_hub_download(repo, fname, repo_type="dataset", revision=rev, local_dir=str(data_dir / repo.replace("/", "_"))))


def load_items(bench, data_dir, since=None):
    path = fetch(bench, data_dir)
    if bench == "gpqa":
        import csv
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        items = []
        for i, r in enumerate(rows):
            choices = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
            order = random.Random(i).sample(range(4), 4)
            shown = [choices[j].strip() for j in order]
            items.append({"id": f"gpqa-{i:03d}", "prompt": GPQA_PROMPT.format(q=r["Question"].strip(), a=shown[0], b=shown[1],
                          c=shown[2], d=shown[3]), "gold": "ABCD"[order.index(0)], "domain": r.get("High-level domain")})
        return items
    if bench.startswith("aime"):
        import pyarrow.parquet as pq
        rows = pq.read_table(path).to_pylist()
        return [{"id": f"{bench}-{r.get('problem_idx', i + 1)}", "prompt": MATH_PROMPT.format(q=r["problem"]),
                 "gold": str(r["answer"]).strip()} for i, r in enumerate(rows)]
    items = []
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        if since and r["contest_date"][:10] < since:
            continue
        starter = (r.get("starter_code") or "").strip()
        prompt = LCB_FUNC.format(q=r["question_content"], starter=starter) if starter else LCB_STDIN.format(q=r["question_content"])
        items.append({"id": f"lcb-{r['question_id']}", "prompt": prompt, "difficulty": r["difficulty"],
                      "date": r["contest_date"][:10], "starter": starter, "func": json.loads(r.get("metadata") or "{}").get("func_name"),
                      "tests": json.loads(r["public_test_cases"]) + lcb_private(r["private_test_cases"])})
    return items


class _NoGlobals(pickle.Unpickler):
    def find_class(self, module, name):   # the private tests are a pickled JSON string: nothing else may load
        raise pickle.UnpicklingError(f"refusing {module}.{name}")


def lcb_private(blob):
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        import io
        return json.loads(_NoGlobals(io.BytesIO(zlib.decompress(base64.b64decode(blob)))).load())


def item_seed(seed_base, item_id):
    """The item's seed: the same for every build and run with this seed base, positive (the server unsets <= 0)."""
    return (zlib.crc32(f"{seed_base}:{item_id}".encode()) & 0x7FFFFFFF) or 1


def read_rows(path):
    """Rows of a results file, the last row per id winning (a --redo-errors rerun appends a new row)."""
    rows = {}
    for line in Path(path).open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            rows[r["id"]] = r
    return list(rows.values())


def is_server_error(r):
    return str(r.get("finish")).startswith("http_")


def chat(url, model, prompt, effort, max_tokens, sampling, timeout=6 * 3600):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
            "max_tokens": max_tokens, "reasoning_effort": effort, **sampling}
    req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.load(r)
    ch = out["choices"][0]
    msg = ch.get("message") or {}
    return {"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
            "finish": ch.get("finish_reason"), "usage": out.get("usage", {}), "wall_s": round(time.perf_counter() - t0, 2)}


def grade_gpqa(item, text):
    m = re.findall(r"Answer\s*[:：]\s*\(?\**\s*([A-D])\b", text)
    pred = m[-1] if m else None
    return pred, pred == item["gold"]


def last_boxed(text):
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    depth, j = 0, i + len("\\boxed{") - 1
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j + 1:k]
    return None


def grade_aime(item, text):
    b = last_boxed(text)
    if b is None:
        return None, False
    tail = b.split("=")[-1]
    digits = re.sub(r"[^0-9]", "", tail.replace("^\\circ", ""))
    try:
        return b, int(digits) == int(item["gold"])
    except ValueError:
        return b, False


LCB_FUNC_RUNNER = """
import json, sys
{code}
_args = [json.loads(l) for l in sys.stdin.read().split("\\n") if l.strip()]
print(json.dumps(getattr(Solution(), {func!r})(*_args)))
"""


def grade_lcb(item, text):
    blocks = re.findall(r"```(?:python|py|Python3?)?\s*\n(.*?)```", text, re.S)
    if not blocks:
        return None, False
    code = blocks[-1]
    src = LCB_FUNC_RUNNER.format(code=code, func=item["func"]) if item["starter"] else code
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "sol.py"
        f.write_text(src, encoding="utf-8")
        for n, t in enumerate(item["tests"]):
            try:
                p = subprocess.run([sys.executable, "-I", str(f)], input=t["input"], capture_output=True, text=True,
                                   timeout=10, cwd=d)
            except subprocess.TimeoutExpired:
                return f"timeout on test {n}", False
            if p.returncode != 0:
                return f"error on test {n}: {p.stderr.strip().splitlines()[-1:] }", False
            if item["starter"]:
                try:
                    ok = json.loads(p.stdout.strip().splitlines()[-1]) == json.loads(t["output"])
                except (json.JSONDecodeError, IndexError):
                    ok = False
            else:
                ok = p.stdout.split() == t["output"].split()
            if not ok:
                return f"wrong on test {n}", False
    return f"passed {len(item['tests'])}", True


GRADERS = {"gpqa": grade_gpqa, "aime25": grade_aime, "aime26": grade_aime, "lcb": grade_lcb}


def run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = load_items(a.bench, Path(a.data or out.parent / "data"), a.since)
    if getattr(a, "ids", None):   # these items only, in this order (a soak picks the longest thinkers)
        want = a.ids.split(",")
        by_id = {it["id"]: it for it in items}
        missing = [i for i in want if i not in by_id]
        if missing:
            raise SystemExit(f"--ids: no {missing} in {a.bench}")
        items = [by_id[i] for i in want]
    if a.limit:
        items = items[:a.limit]
    if a.shard:   # i/n: every n-th item from i, so each card gets the same mix of easy and long items
        i, n = map(int, a.shard.split("/"))
        items = items[i::n]
    res_path = out / f"{a.bench}.jsonl"
    prior = read_rows(res_path) if res_path.exists() else []
    done = {r["id"] for r in prior if not (a.redo_errors and is_server_error(r))}
    todo = [it for it in items if it["id"] not in done]
    sampling = {"temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k, "min_p": a.min_p,
                "presence_penalty": a.presence_penalty, "repetition_penalty": a.repetition_penalty}
    print(f"[{a.bench}] {len(items)} items, {len(done)} done, {len(todo)} to run, parallel {a.parallel}", flush=True)
    lock = threading.Lock()
    abort_event = threading.Event()
    abort_reason: list[str] = []
    stats = {"attempted": 0, "errors": 0, "consec_errors": 0, "correct": 0, "truncated": 0}
    ff_after = max(0, getattr(a, "fail_fast_after", 12))
    ff_min_acc = float(getattr(a, "min_accuracy", 0.20))
    ff_max_err = float(getattr(a, "max_error_rate", 0.30))
    ff_max_trunc = float(getattr(a, "max_trunc_rate", 0.50))

    def _check_fail_fast():
        if abort_event.is_set() or ff_after <= 0:
            return
        if stats["consec_errors"] >= 5:
            abort_reason.append(f"{stats['consec_errors']} consecutive request errors")
            abort_event.set()
            return
        n = stats["attempted"]
        if n < ff_after:
            return
        err_rate = stats["errors"] / n
        if err_rate > ff_max_err:
            abort_reason.append(f"error rate {err_rate:.0%} ({stats['errors']}/{n}) > {ff_max_err:.0%}")
            abort_event.set()
            return
        scored = n - stats["errors"]
        if scored >= ff_after:
            acc = stats["correct"] / scored
            trunc_rate = stats["truncated"] / scored
            if acc < ff_min_acc:
                abort_reason.append(f"accuracy {acc:.0%} ({stats['correct']}/{scored}) < {ff_min_acc:.0%} after {scored} items")
                abort_event.set()
            elif trunc_rate > ff_max_trunc:
                abort_reason.append(f"truncation rate {trunc_rate:.0%} ({stats['truncated']}/{scored}) > {ff_max_trunc:.0%}")
                abort_event.set()

    def one(it):
        if abort_event.is_set():
            return
        seed = item_seed(a.seed_base, it["id"])
        try:
            r = chat(a.url, a.model, it["prompt"], a.effort, a.max_tokens, {**sampling, "seed": seed})
            pred, ok = GRADERS[a.bench](it, r["content"])
        except urllib.error.HTTPError as e:
            # the server answered with an error: that is the model's result for this item (counted wrong, kept, so a
            # resume does not quietly retry until it passes); a dropped connection below is retried on resume instead
            detail = e.read().decode(errors="replace")[:300]
            r = {"content": "", "finish": f"http_{e.code}", "usage": {}, "wall_s": None, "error": detail}
            pred, ok = None, False
            print(f"[{a.bench}] {it['id']} HTTP {e.code}: {detail[:160]}", flush=True)
        except (urllib.error.URLError, TimeoutError, OSError, KeyError) as e:
            print(f"[{a.bench}] {it['id']} request failed: {e}", flush=True)
            with lock:
                stats["attempted"] += 1
                stats["errors"] += 1
                stats["consec_errors"] += 1
                _check_fail_fast()
            return
        rec = {"id": it["id"], "bench": a.bench, "correct": bool(ok), "pred": pred, "gold": it.get("gold"),
               "finish": r["finish"], "completion_tokens": r["usage"].get("completion_tokens"),
               "prompt_tokens": r["usage"].get("prompt_tokens"), "wall_s": r["wall_s"],
               "difficulty": it.get("difficulty"), "domain": it.get("domain"), "date": it.get("date"),
               "answer_tail": r["content"][-300:], "content": r["content"], "reasoning": r.get("reasoning", ""), "error": r.get("error"), "effort": a.effort, "sampling": sampling, "seed": seed,
               "max_tokens": a.max_tokens, "tag": a.tag}
        with lock:
            with res_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if a.echo:
                print("@@REC " + json.dumps(rec), flush=True)
            stats["attempted"] += 1
            stats["consec_errors"] = 0
            if ok:
                stats["correct"] += 1
            if r["finish"] == "length":
                stats["truncated"] += 1
            _check_fail_fast()
        print(f"[{a.bench}] {it['id']} {'OK ' if ok else 'BAD'} pred={str(pred)[:40]} gold={it.get('gold')} "
              f"{rec['completion_tokens']} tok {r['wall_s']} s finish={r['finish']}", flush=True)

    with cf.ThreadPoolExecutor(a.parallel) as ex:
        futs = [ex.submit(one, it) for it in todo]
        for fut in cf.as_completed(futs):
            fut.result()
            if abort_event.is_set():
                for pending in futs:
                    pending.cancel()
                break
    if res_path.exists():
        print(json.dumps(summarize(res_path)), flush=True)
    if abort_event.is_set():
        reason = abort_reason[0] if abort_reason else "fail-fast triggered"
        print(f"[{a.bench}] FAIL-FAST ABORT: {reason} (stats={stats})", file=sys.stderr, flush=True)
        sys.exit(3)


def summarize(path):
    """Score over the items the server answered; server errors are listed apart (a finding, not a wrong answer)."""
    allrows = read_rows(path)
    if not allrows:
        return {}
    errs = [r for r in allrows if is_server_error(r)]
    rows = [r for r in allrows if not is_server_error(r)] or allrows
    bench = allrows[0]["bench"]
    n, ok = len(rows), sum(r["correct"] for r in rows)
    toks = [r["completion_tokens"] or 0 for r in rows]
    s = {"bench": bench, "n": n, "of": TOTAL.get(bench), "correct": ok, "pct": round(100 * ok / n, 2),
         "truncated": sum(r["finish"] == "length" for r in rows), "mean_completion_tokens": round(sum(toks) / n),
         "max_completion_tokens": max(toks), "server_errors": len(errs), "server_error_ids": [r["id"] for r in errs],
         "max_tokens": rows[0].get("max_tokens"), "effort": rows[0].get("effort"),
         "sampling": rows[0].get("sampling"), "tag": rows[0].get("tag")}
    # what the old 32,768-token cap would have scored: an item that needed more counts wrong there
    long = [r for r in rows if (r["completion_tokens"] or 0) > OLD_CAP]
    s["over_32k"] = [{"id": r["id"], "tokens": r["completion_tokens"], "correct": r["correct"], "finish": r["finish"]}
                     for r in sorted(long, key=lambda r: -r["completion_tokens"])]
    s["pct_within_32k"] = round(100 * sum(r["correct"] and (r["completion_tokens"] or 0) <= OLD_CAP for r in rows) / n, 2)
    # the long tail that sets an exam's finish time: items past 100K tokens, their share of every token, how many were right
    tail = [r for r in rows if (r["completion_tokens"] or 0) > 100_000]
    s["over_100k"] = {"n": len(tail), "right": sum(r["correct"] for r in tail),
                      "token_share_pct": round(100 * sum(r["completion_tokens"] for r in tail) / max(1, sum(toks)), 1)}
    s["commits"] = sorted({str(r.get("tag", "")).rsplit("-", 1)[-1] for r in rows})
    if bench in OFFICIAL:
        s["official"] = OFFICIAL[bench][1]
    if bench == "lcb":
        for d in ("easy", "medium", "hard"):
            sub = [r for r in rows if r.get("difficulty") == d]
            if sub:
                s[f"pct_{d}"] = round(100 * sum(r["correct"] for r in sub) / len(sub), 1)
                s[f"n_{d}"] = len(sub)
        s["dates"] = f"{min(r['date'] for r in rows)}..{max(r['date'] for r in rows)}"
    return s


LOOP_DETECTOR = Path(__file__).resolve().parent.parent / "research/external/PolyStrata/terminal/serve/server_parts/base.py"
LOOP_STEP_CHARS = 2048   # ~512 tokens of English/code, the server's LOOP_CHECK_EVERY


def load_loop_detector(path=LOOP_DETECTOR):
    import importlib.util
    spec = importlib.util.spec_from_file_location("_poly_serve_base", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.reasoning_repeat_coverage, mod.LOOP_COVERAGE


def first_loop(text, coverage_fn, threshold, step=LOOP_STEP_CHARS):
    """(char offset of the first check that reads as a loop or None, highest coverage seen), checking growing
    prefixes the way the server checks the live reasoning."""
    best = 0.0
    for end in list(range(step, len(text), step)) + [len(text)]:
        c = coverage_fn(text[:end])
        best = max(best, c)
        if c >= threshold:
            return end, best
    return None, best


def loops(a):
    coverage_fn, threshold = load_loop_detector(Path(a.detector) if a.detector else LOOP_DETECTOR)
    out = []
    for path in sorted(Path(a.dir).glob("*.jsonl")):
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        s = {"bench": path.stem, "n": len(rows), "no_reasoning_saved": 0, "flagged_correct": [], "flagged_wrong": [],
             "threshold": threshold}
        for r in rows:
            text = r.get("reasoning")
            if not text:
                s["no_reasoning_saved"] += 1
                continue
            at, best = first_loop(text, coverage_fn, threshold)
            if at is not None:
                s["flagged_correct" if r["correct"] else "flagged_wrong"].append(
                    {"id": r["id"], "at_char": at, "of_chars": len(text), "coverage": round(best, 3)})
        print(json.dumps(s), flush=True)
        out.append(s)
    return out


def report(a):
    sums = [summarize(p) for p in sorted(Path(a.dir).glob("*.jsonl"))]
    for s in sums:
        print(json.dumps(s))
    if a.push:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
        from telemetry import push_run
        for s in sums:
            push_run(dict(run_id=f"frontier-{s['bench']}-{Path(a.dir).name}", ts_ms=int(time.time() * 1000), host="colab",
                          kind="eval", model_id=a.model_id or Path(a.dir).name, stage=f"frontier-{s['bench']}",
                          status="completed", artifact_path=str(Path(a.dir) / f"{s['bench']}.jsonl"), notes=json.dumps(s)))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p: the discordant items as a fair coin (binomial(b + c, 1/2))."""
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(rows_a, rows_b):
    """Per-item pairing of two runs of one bench: ids both answered without a server error."""
    A = {r["id"]: r for r in rows_a}
    B = {r["id"]: r for r in rows_b}
    skipped = sorted(i for i in A.keys() & B.keys() if is_server_error(A[i]) or is_server_error(B[i]))
    ids = sorted(i for i in A.keys() & B.keys() if i not in skipped)
    both = sum(A[i]["correct"] and B[i]["correct"] for i in ids)
    only_a = sum(A[i]["correct"] and not B[i]["correct"] for i in ids)
    only_b = sum(B[i]["correct"] and not A[i]["correct"] for i in ids)
    n = len(ids)
    s = {"n_paired": n, "both": both, "only_a": only_a, "only_b": only_b, "neither": n - both - only_a - only_b,
         "skipped_server_error": skipped, "only_in_a": len(A.keys() - B.keys()), "only_in_b": len(B.keys() - A.keys())}
    if n:
        d = (only_a - only_b) / n
        se = ((only_a + only_b) - (only_a - only_b) ** 2 / n) ** 0.5 / n
        s.update(a_pct=round(100 * (both + only_a) / n, 2), b_pct=round(100 * (both + only_b) / n, 2),
                 diff_pts=round(100 * d, 2), ci95_pts=[round(100 * (d - 1.96 * se), 2), round(100 * (d + 1.96 * se), 2)],
                 mcnemar_p=round(mcnemar_exact(only_a, only_b), 4),
                 # the smallest gap this many items could call real at p < 0.05, at this run's discordance rate
                 resolvable_pts=round(100 * 1.96 * ((only_a + only_b) or 1) ** 0.5 / n, 2))
        s["verdict"] = "separates (p < 0.05)" if s["mcnemar_p"] < 0.05 else "cannot separate these builds"
    return s


def compare(a):
    out = {}
    for pa in sorted(Path(a.a).glob("*.jsonl")):
        pb = Path(a.b) / pa.name
        if pb.exists():
            out[pa.stem] = {"a": Path(a.a).name, "b": Path(a.b).name, **paired(read_rows(pa), read_rows(pb))}
            print(json.dumps({"bench": pa.stem, **out[pa.stem]}), flush=True)
    return out


def recover(a):
    """Rebuild <out>/<bench>.jsonl from the `@@REC` lines of one or more job logs (the last line per id wins)."""
    rows = {}
    for log in a.logs:
        for line in Path(log).open(encoding="utf-8", errors="replace"):
            i = line.find("@@REC ")
            raw = line.lstrip().startswith("{")   # a results file (a shard's <bench>.jsonl) merges the same way
            if i >= 0 or raw:
                try:
                    r = json.loads(line if raw else line[i + 6:])
                except json.JSONDecodeError:
                    continue   # a line cut by a dropped stream: that item reruns on resume
                rows[(r["bench"], r["id"])] = r
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    benches = sorted({b for b, _ in rows})
    for b in benches:
        prior = {r["id"]: r for r in read_rows(out / f"{b}.jsonl")} if (out / f"{b}.jsonl").exists() else {}
        prior.update({i: r for (bb, i), r in rows.items() if bb == b})
        tmp = out / f"{b}.jsonl.tmp"
        tmp.write_text("".join(json.dumps(r) + "\n" for r in prior.values()), encoding="utf-8")
        tmp.replace(out / f"{b}.jsonl")
        print(f"{b}: {len(prior)} rows -> {out / f'{b}.jsonl'}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("dir")
        ap.add_argument("--push", action="store_true")
        ap.add_argument("--model-id", default=None, help="telemetry model_id (default: the folder name)")
        return report(ap.parse_args())
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("a")
        ap.add_argument("b")
        return compare(ap.parse_args())
    if len(sys.argv) > 1 and sys.argv[1] == "recover":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("logs", nargs="+")
        ap.add_argument("--out", required=True)
        return recover(ap.parse_args())
    if len(sys.argv) > 1 and sys.argv[1] == "loops":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("dir")
        ap.add_argument("--detector", default=None, help="path to PolyStrata serve/server_parts/base.py")
        return loops(ap.parse_args())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bench", choices=list(PINS))
    ap.add_argument("--url", default="http://127.0.0.1:11435")
    ap.add_argument("--model", default="qwen4-jonslatest")
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default=None, help="comma list of item ids to run (e.g. aime26-29,aime26-18)")
    ap.add_argument("--since", default=None, help="lcb: only problems from this contest date on")
    ap.add_argument("--max-tokens", type=int, default=262144, help="card: up to 262,144 reasoning tokens; the server fits it to the slot")
    # the Qwen4-35B-A3B card's thinking-mode sampling (Best Practices, read 2026-12-09)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--seed-base", type=int, default=1, help="per-item seed = crc32(seed_base:id); same across builds")
    ap.add_argument("--tag", default=None, help="build/engine label kept on every row (e.g. fast-34a6698)")
    ap.add_argument("--echo", action="store_true", help="also print each row as '@@REC <json>' (pool VMs: no Drive)")
    ap.add_argument("--shard", default=None, help="i/n: run items i, i+n, i+2n, ... (cards in parallel; merge with recover)")
    ap.add_argument("--redo-errors", action="store_true", help="rerun items whose last row is a server error")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--fail-fast-after", type=int, default=12, help="Abort early if accuracy/error/truncation breaches thresholds after N items (0 disables)")
    ap.add_argument("--min-accuracy", type=float, default=0.20, help="Fail-fast minimum accuracy after --fail-fast-after items (default 0.20)")
    ap.add_argument("--max-error-rate", type=float, default=0.30, help="Fail-fast max request error rate (default 0.30)")
    ap.add_argument("--max-trunc-rate", type=float, default=0.50, help="Fail-fast max length-truncation rate (default 0.50)")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
