"""Replay real OpenCode sessions through PolyStrata's copy-from-context drafter and price longer lookup windows.

Mirrors engine/src/spec/suffix_drafter.cpp (trigram index, 4 most recent ends, longest match up to 64, ties to
the newer) and the window rule in engine/src/poly/main.cpp (a match of kCopyMatch=8+ may fill the whole --window;
shorter matches and MTP stay at 4).  Every decode token is the model's own output in a real session: reasoning,
answer text, and tool calls rendered as Qwen4's template writes them (raw parameter values, not JSON).

Round cost on the RTX 3070 comes from measured probes: c(1) one-token round, c(4) an MTP round, and in between the
number of distinct experts a window touches (8 of 256 per layer per token), since a wider window pays for experts
that miss VRAM.  --cost-model linear is the pessimistic bound (every token costs as much as tokens 2-4 did).

  python tools/ngram_lookup_sim.py [--model-filter qwen4] [--windows 4,8,16,32,64] [--drafter v1|v5] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

DB = Path.home() / ".local/share/opencode/opencode.db"
TOKENIZER = Path(__file__).resolve().parent / "qwen4-gateway/poly-tokenizer/tokenizer/tokenizer.json"
K_COPY_MATCH = 8
K_BLOCK_WINDOW = 4
WAYS = 4
MAX_MATCH = 64
MIN_MATCH = 3


def load_tokenizer():
    """Qwen4's byte-level BPE from the gateway's vocab/merges (its tokenizer.json is llama.cpp's metadata, not HF's)."""
    from tokenizers import AddedToken, Regex, Tokenizer, models, pre_tokenizers
    d = TOKENIZER.parent
    meta = json.loads(TOKENIZER.read_text(encoding="utf-8"))
    vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
    bpe = models.BPE.from_file(str(d / "vocab.json"), str(d / "merges.txt"))
    bpe.ignore_merges = bool(meta.get("ignore_merges"))
    t = Tokenizer(bpe)
    t.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(meta["pre_pattern"]), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    t.add_special_tokens([AddedToken(s, special=True) for s in vocab if s.startswith("<|") or s in (
        "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")])
    return t


def render_tool_call(part: dict) -> str:
    args = (part.get("state") or {}).get("input") or {}
    out = [f"<tool_call>\n<function={part.get('name', '')}>\n"]
    for k, v in args.items():
        out.append(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n")
    out.append("</function>\n</tool_call>")
    return "".join(out)


def tool_result(part: dict) -> str:
    st = part.get("state") or {}
    chunks = [c.get("text", "") for c in st.get("content") or [] if isinstance(c, dict)]
    if not chunks and isinstance(st.get("error"), dict):
        chunks = [st["error"].get("message", "")]
    return "<tool_response>\n" + "\n".join(chunks) + "\n</tool_response>"


def load_sessions(model_filter: str | None, db: Path = DB):
    """Yield (session_id, model, [(text, is_decode, msg_index)]) in turn order."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute("select session_id, type, seq, data from session_message order by session_id, seq").fetchall()
    by_sid: dict[str, list] = defaultdict(list)
    for sid, typ, seq, data in rows:
        by_sid[sid].append((typ, json.loads(data)))
    for sid, msgs in by_sid.items():
        models = {m["model"]["id"] for t, m in msgs if t == "assistant" and isinstance(m.get("model"), dict)}
        if model_filter and not any(model_filter in x for x in models):
            continue
        segs = []
        for i, (typ, m) in enumerate(msgs):
            if typ in ("user", "system", "synthetic"):
                if m.get("text"):
                    segs.append((f"<|im_start|>{typ}\n{m['text']}<|im_end|>\n", False, i))
            elif typ == "assistant":
                if model_filter and model_filter not in (m.get("model") or {}).get("id", ""):
                    decode = False   # another model's turn in a mixed session: context only
                else:
                    decode = True
                segs.append(("<|im_start|>assistant\n", False, i))
                for p in m.get("content") or []:
                    if p.get("type") == "reasoning" and p.get("text"):
                        segs.append(("<think>\n" + p["text"] + "\n</think>\n", decode, i))
                    elif p.get("type") == "text" and p.get("text"):
                        segs.append((p["text"], decode, i))
                    elif p.get("type") == "tool":
                        segs.append((render_tool_call(p), decode, i))
                        segs.append(("<|im_end|>\n<|im_start|>user\n" + tool_result(p) + "<|im_end|>\n", False, i))
                segs.append(("<|im_end|>\n", False, i))
        if any(d for _, d, _ in segs):
            yield sid, sorted(models), segs


def copy_runs(hist: list[int], drafter: str = "v1") -> tuple[list[int], list[int], list[int]]:
    """For each position i (the next token to write is hist[i]), with history hist[:i]: the drafter's match length,
    its proposal length (up to 63), and how many of the proposed tokens equal the real continuation.

    drafter "v1": PolyStrata's suffix_drafter.cpp (trigram index, 4 ends).  "v5": upstream alesha-pro/Strata 758f359
    (8 ends, the last hit's sequential continuation tried first, then a 6-gram index, then the trigram index)."""
    v5 = drafter == "v5"
    ways = 8 if v5 else WAYS
    n = len(hist)
    match = [0] * n
    prop = [0] * n
    acc = [0] * n
    table: dict[tuple, list[int]] = {}
    table6: dict[tuple, list[int]] = {}
    last_end = last_cur = -1
    for i in range(n):
        cur = i - 1   # last token of the history
        if cur >= 3:
            best_len, best_end = 0, -1

            def cand(p: int) -> None:
                nonlocal best_len, best_end
                if p >= cur:
                    return
                ln = 0
                while ln < MAX_MATCH and ln <= p and hist[p - ln] == hist[cur - ln]:
                    ln += 1
                if ln > best_len:
                    best_len, best_end = ln, p

            if v5:
                if last_cur >= 0 and cur > last_cur and cur - last_cur <= 256 and last_end + (cur - last_cur) < cur:
                    cand(last_end + (cur - last_cur))
                if cur >= 5 and best_len < MAX_MATCH:
                    for p in table6.get(tuple(hist[cur - 5: cur + 1]), ()):
                        cand(p)
            if best_len < MAX_MATCH:
                for p in table.get((hist[cur - 2], hist[cur - 1], hist[cur]), ()):   # most recent first
                    cand(p)
            if best_len >= MIN_MATCH:
                last_end, last_cur = best_end, cur
                k = min(63, cur - best_end)
                a = 0
                while a < k and i + a < n and hist[best_end + 1 + a] == hist[i + a]:
                    a += 1
                match[i], prop[i], acc[i] = best_len, k, a
        if i >= 2:
            lst = table.setdefault((hist[i - 2], hist[i - 1], hist[i]), [])
            lst.insert(0, i)
            del lst[ways:]
        if v5 and i >= 5:
            lst = table6.setdefault(tuple(hist[i - 5: i + 1]), [])
            lst.insert(0, i)
            del lst[ways:]
    return match, prop, acc


class Cost:
    """Round time (ms) for a window of t tokens on the RTX 3070, latest's placement."""

    def __init__(self, c1: float, c4: float, model: str, per_token_ms: float = 0.5):
        self.c1, self.c4, self.model, self.b = c1, c4, model, per_token_ms
        u = lambda t: 256.0 * (1.0 - (1.0 - 8.0 / 256.0) ** t)
        self.u = u
        self.alpha = (c4 - c1 - per_token_ms * 3) / (u(4) - u(1))

    def __call__(self, t: int) -> float:
        if self.model == "linear":
            return self.c1 + (self.c4 - self.c1) / 3.0 * (t - 1)
        return self.c1 + self.alpha * (self.u(t) - self.u(1)) + self.b * (t - 1)


def simulate(is_decode: list[bool], match, prop, acc, window: int, cost: Cost,
             mtp_p: float, rng: random.Random, q_by_match: dict | None):
    """Walk the decode stretches round by round.  Returns (tokens, ms, lookup_tokens, rounds, lookup_rounds, wasted)."""
    tokens = ms = lk_tok = rounds = lk_rounds = wasted = 0
    n = len(is_decode)
    i = 0
    while i < n:
        if not is_decode[i]:
            i += 1
            continue
        j = i
        while j < n and is_decode[j]:
            j += 1
        pos = i
        while pos < j:
            left = j - pos
            m = match[pos]
            cap = (window if m >= K_COPY_MATCH else min(window, K_BLOCK_WINDOW)) - 1
            k = min(prop[pos], cap, left - 1 if left > 1 else 0)
            use_lookup = False
            if k > 0 and m >= K_COPY_MATCH:
                # the engine's policy: the lookup window only when its expected tokens per ms beat the MTP's
                q = (q_by_match or {}).get(min(m, 64), 0.9)
                best_t, best_rate = 1, 0.0
                for t in range(2, k + 2):
                    e = sum(q ** r for r in range(t))
                    rate = e / cost(t)
                    if rate > best_rate:
                        best_rate, best_t = rate, t
                mtp_e = sum(mtp_p ** r for r in range(K_BLOCK_WINDOW))
                if best_rate > mtp_e / cost(K_BLOCK_WINDOW):
                    use_lookup, k = True, best_t - 1
            if use_lookup:
                a = min(acc[pos], k)
                step = min(a + 1, left)
                ms += cost(k + 1)
                lk_tok += a
                lk_rounds += 1
                wasted += k - a
            else:
                a = 0
                while a < K_BLOCK_WINDOW - 1 and rng.random() < mtp_p:
                    a += 1
                step = min(a + 1, left)
                ms += cost(K_BLOCK_WINDOW)
            rounds += 1
            tokens += step
            pos += step
        i = j
    return tokens, ms, lk_tok, rounds, lk_rounds, wasted


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-filter", default="qwen4", help="decode only these models' turns ('' = every model)")
    ap.add_argument("--windows", default="4,8,16,32,64")
    ap.add_argument("--c1", type=float, default=22.0, help="ms for a 1-token round (measured 20-27)")
    ap.add_argument("--c4", type=float, default=35.5, help="ms for a 4-token MTP round (fx-iq4: 2,094 ms / 59 rounds)")
    ap.add_argument("--mtp-p", type=float, default=0.72, help="MTP per-draft accept (2.73 tokens/round measured)")
    ap.add_argument("--cost-model", choices=("experts", "linear"), default="experts")
    ap.add_argument("--max-session-tokens", type=int, default=400_000)
    ap.add_argument("--drafter", choices=("v1", "v5"), default="v1",
                    help="v1 = PolyStrata's trigram drafter, v5 = upstream SuffixDrafter v5 (6-gram + cursor, 8 ends)")
    ap.add_argument("--db", type=Path, default=DB, help="OpenCode session database (a copy works, e.g. on the VPS)")
    ap.add_argument("--json")
    args = ap.parse_args()

    tok = load_tokenizer()
    windows = [int(w) for w in args.windows.split(",")]
    cost = Cost(args.c1, args.c4, args.cost_model)

    sessions = []
    for sid, models, segs in load_sessions(args.model_filter or None, args.db):
        hist, dec = [], []
        for text, d, _ in segs:
            ids = tok.encode(text, add_special_tokens=False).ids
            hist += ids
            dec += [d] * len(ids)
        hist, dec = hist[: args.max_session_tokens], dec[: args.max_session_tokens]
        sessions.append((sid, models, hist, dec, *copy_runs(hist, args.drafter)))
    print(f"{len(sessions)} sessions, {sum(len(s[2]) for s in sessions):,} tokens, "
          f"{sum(sum(s[3]) for s in sessions):,} decode tokens", file=sys.stderr)

    # the engine learns q per match length from its own rounds; here, from the data (per-token accept within proposals)
    hit = defaultdict(float)
    tot = defaultdict(float)
    for _, _, hist, dec, match, prop, acc in sessions:
        for i, d in enumerate(dec):
            if d and match[i] >= K_COPY_MATCH and prop[i] > 0:
                m = min(match[i], 64)
                hit[m] += min(acc[i], prop[i])
                tot[m] += min(acc[i], prop[i]) + (1 if acc[i] < prop[i] else 0)
    q_by_match = {m: hit[m] / tot[m] for m in tot if tot[m] > 0}

    # coverage: decode tokens that sit inside an exact copy the drafter could have proposed
    n_dec = cov_any = cov8 = 0
    run_hist = defaultdict(int)
    for _, _, hist, dec, match, prop, acc in sessions:
        i = 0
        while i < len(dec):
            if not dec[i]:
                i += 1
                continue
            n_dec += 1
            if match[i] >= MIN_MATCH and acc[i] > 0:
                cov_any += 1
            if match[i] >= K_COPY_MATCH and acc[i] >= 8:
                cov8 += 1
            i += 1
        # run lengths, walked once per run start
        i = 0
        while i < len(dec):
            if dec[i] and match[i] >= K_COPY_MATCH and acc[i] > 0:
                run = acc[i] + 1
                b = 1 if run < 4 else 4 if run < 8 else 8 if run < 16 else 16 if run < 32 else 32 if run < 64 else 64
                run_hist[b] += run
                i += run
            else:
                i += 1

    out = {"sessions": len(sessions), "decode_tokens": n_dec,
           "coverage_any_match_pct": 100 * cov_any / max(n_dec, 1),
           "coverage_in_runs_ge8_pct": 100 * cov8 / max(n_dec, 1),
           "copy_tokens_by_run_length": {f">={b}": v for b, v in sorted(run_hist.items())},
           "cost_ms": {t: round(cost(t), 1) for t in (1, 2, 4, 8, 16, 32, 64)},
           "arms": {}}
    base_ms = None
    for w in windows:
        rng = random.Random(1)
        T = MS = LK = R = LR = W = 0
        per_turn = []
        for _, _, hist, dec, match, prop, acc in sessions:
            t, ms, lk, r, lr, wa = simulate(dec, match, prop, acc, w, cost, args.mtp_p, rng, q_by_match)
            T += t; MS += ms; LK += lk; R += r; LR += lr; W += wa
        tps = 1000 * T / MS
        base_ms = base_ms or MS
        out["arms"][w] = {"tok_s": round(tps, 1), "tokens_per_round": round(T / R, 2), "lookup_drafts_accepted_pct_of_decode": round(100 * LK / T, 1),
                          "lookup_rounds": LR, "wasted_draft_tokens": W, "decode_speedup_vs_w4": round(base_ms / MS, 3)}
    print(json.dumps(out, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
