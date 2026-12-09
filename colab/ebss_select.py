"""Expert-balanced calibration selection (after MoEQuant's expert-balanced self-sampling, arXiv:2505.03804).

GPTQ on an MoE only sees the tokens routed to each expert, and a plain prose/code/math corpus leaves rare experts
with a handful of rows (the GPTQ logs show `rows/expert min 0`), so their Hessians are almost pure prior.
MoEQuant fixes this by calibrating on the model's own generations chosen for expert balance. This tool does the
sequence-level version on llama.cpp: a pool of candidate documents (the teacher's own continuations from
colab/ebss_generate.py plus the original corpus) is routed once with `Q4_HDUMP_IDS_ONLY=1 llama-imatrix`, and a
lazy-greedy pass picks documents that fill every (layer, expert) up to an equal quota per token of budget
(a monotone submodular coverage objective, so greedy is within 1 - 1/e of the best subset).

usage: python ebss_select.py --pool pool.jsonl --ids-dir DIR --budget-tokens 262144
       --out calib_ebss.txt --report ebss_report.json [--hotness-out hotness.json]
pool.jsonl: one {"text", "source", "n_tokens"} per line, in the order of pool.txt (the texts joined by SEP)
that llama-imatrix routed.
"""
import argparse, glob, heapq, json, os, re

import numpy as np

SEP = '\n\n'
N_USED = 8


def load_ids(ids_dir):
    files = sorted(glob.glob(os.path.join(ids_dir, 'L*_ids.bin')), key=lambda p: int(re.findall(r'L(\d+)_', p)[0]))
    if not files:
        raise FileNotFoundError(f'no L*_ids.bin in {ids_dir}')
    arrs = [np.fromfile(p, dtype=np.int16).reshape(-1, N_USED) for p in files]
    n = {len(a) for a in arrs}
    if len(n) != 1:
        raise ValueError(f'layers routed different token counts: {sorted(n)}')
    return np.stack(arrs)  # [layers, tokens, 8]


def doc_spans(n_tokens, sep_tokens, n_rows, tolerance=0.02):
    """Token span of every document in the routed stream. Tokenizing per document and adding the separator is an
    approximation of tokenizing the joined text; it is checked against the rows llama-imatrix actually routed
    (full n_ctx chunks only, so up to one chunk short)."""
    lens = np.asarray(n_tokens, dtype=np.int64) + sep_tokens
    ends = np.cumsum(lens)
    starts = ends - lens
    total = int(ends[-1]) if len(ends) else 0
    if not (n_rows <= total * (1 + tolerance) and n_rows >= total * (1 - tolerance) - 4096):
        raise ValueError(f'routed rows {n_rows} do not match the pool token count {total}: pool.jsonl and pool.txt '
                         'are out of sync or the tokenizer differs from the model')
    return starts, np.minimum(ends, n_rows)


def doc_counts(ids, starts, ends, n_exp):
    """[docs, layers, n_exp] routing counts per document."""
    L = ids.shape[0]
    out = np.zeros((len(starts), L, n_exp), dtype=np.int32)
    for i, (a, b) in enumerate(zip(starts, ends)):
        if b <= a:
            continue
        seg = ids[:, a:b, :].reshape(L, -1).astype(np.int64)
        offs = (np.arange(L)[:, None] * n_exp + seg).reshape(-1)
        out[i] = np.bincount(offs, minlength=L * n_exp).reshape(L, n_exp)
    return out


def greedy_select(counts, n_tokens, budget, quota):
    """Lazy greedy max of sum over (layer, expert) of min(count, quota) per token spent, within the budget."""
    C = np.zeros(counts.shape[1:], dtype=np.int64)

    def gain(i):
        return float((np.minimum(C + counts[i], quota) - np.minimum(C, quota)).sum()) / max(int(n_tokens[i]), 1)

    heap = [(-gain(i), i) for i in range(len(counts)) if n_tokens[i] > 0]
    heapq.heapify(heap)
    chosen, spent = [], 0
    while heap and spent < budget:
        neg, i = heapq.heappop(heap)
        g = gain(i)
        if heap and g < -heap[0][0] - 1e-12:
            heapq.heappush(heap, (-g, i))  # stale bound: re-score and retry
            continue
        if g <= 0:
            break
        if spent + n_tokens[i] > budget * 1.02:
            continue
        chosen.append(i)
        spent += int(n_tokens[i])
        C += counts[i]
    return chosen, spent, C


def coverage(C, min_rows):
    return {'min': int(C.min()), 'median': float(np.median(C)), 'p05': float(np.percentile(C, 5)),
            f'frac_ge_{min_rows}': float((C >= min_rows).mean())}


def hotness(counts, top=N_USED):
    """{layer: share of routed tokens that land on the layer's `top` busiest experts} over the whole pool, the
    routing-concentration order colab/evopress_search.py seeds its precision search with."""
    per_layer = counts.sum(0).astype(np.float64)  # [layers, n_exp]
    tot = np.maximum(per_layer.sum(1), 1.0)
    return {str(L): float(np.sort(per_layer[L])[::-1][:top].sum() / tot[L]) for L in range(per_layer.shape[0])}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', required=True)
    ap.add_argument('--ids-dir', required=True)
    ap.add_argument('--sep-tokens', type=int, default=1)
    ap.add_argument('--n-exp', type=int, default=256)
    ap.add_argument('--budget-tokens', type=int, required=True)
    ap.add_argument('--min-rows', type=int, default=64)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--report', required=True)
    ap.add_argument('--hotness-out', default=None, help='write {layer: top-8 routing share} for evopress_search')
    a = ap.parse_args(argv)
    docs = [json.loads(l) for l in open(a.pool, encoding='utf-8') if l.strip()]
    n_tok = np.array([int(d['n_tokens']) for d in docs])
    ids = load_ids(a.ids_dir)
    starts, ends = doc_spans(n_tok, a.sep_tokens, ids.shape[1])
    counts = doc_counts(ids, starts, ends, a.n_exp)
    quota = a.budget_tokens * N_USED / a.n_exp
    chosen, spent, C = greedy_select(counts, n_tok, a.budget_tokens, quota)

    # Baseline for the report: the same budget drawn at random from the original corpus documents only.
    rng = np.random.default_rng(a.seed)
    corpus_idx = [i for i, d in enumerate(docs) if d.get('source') != 'self']
    base, b_spent = [], 0
    for i in rng.permutation(corpus_idx):
        if b_spent >= a.budget_tokens:
            break
        base.append(int(i))
        b_spent += int(n_tok[i])
    C_base = counts[base].sum(0) if base else np.zeros_like(C)

    order = rng.permutation(len(chosen))
    with open(a.out, 'w', encoding='utf-8') as f:
        f.write(SEP.join(docs[chosen[j]]['text'] for j in order))
    sources = {}
    for i in chosen:
        sources[docs[i].get('source', '?')] = sources.get(docs[i].get('source', '?'), 0) + int(n_tok[i])
    report = {'budget_tokens': a.budget_tokens, 'selected_tokens': spent, 'selected_docs': len(chosen),
              'pool_docs': len(docs), 'pool_tokens': int(n_tok.sum()), 'quota_per_expert': quota,
              'tokens_by_source': sources, 'layers': int(ids.shape[0]),
              'coverage_selected': coverage(C, a.min_rows), 'coverage_random_corpus': coverage(C_base, a.min_rows)}
    with open(a.report, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    if a.hotness_out:
        with open(a.hotness_out, 'w', encoding='utf-8') as f:
            json.dump(hotness(counts), f, indent=2)
    print(json.dumps(report), flush=True)
    return report


if __name__ == '__main__':
    main()
