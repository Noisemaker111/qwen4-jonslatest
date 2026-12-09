"""EvoPress-style search (arXiv:2410.14649) for per-tensor expert precision under a core-size budget.

The DP plans in research/obliterated_dp_quant_plan.json pick levels from a per-tensor proxy score that assumes
errors add up; EvoPress drops that assumption and scores whole candidate models by measured KL divergence vs the
Q8_0 teacher. Candidates are stitched from per-level banks (colab/gguf_stitch.py: only shard 1 is rewritten),
scored with `llama-perplexity --kl-divergence` on a fitness corpus that is NOT the pinned KLD gate corpus, and
evolved with EvoPress's level-switch mutation (raise one tensor a level, lower another, stay in budget) and
multi-step selection (all offspring on a few chunks, the best re-scored on more before replacing the parent).

Hot experts: GGUF stores all experts of one layer in one tensor with one type, so precision can only follow
hotness per layer tensor. The start genome is the largest exact-DP plan under the budget (--seed-plan; else all
lowest level), then raises tensors in order of routing concentration (share of routed tokens that land on the
layer's 8 busiest experts, from the EBSS ids dump) until the budget is used, and the search moves on from there.
A dozen generations move only a few dozen tensors, so the seed decides most of the result. State is saved every generation so a preempted VM resumes where it stopped.

usage: python evopress_search.py --base Q8.gguf --bank IQ4_XS=b_iq4.gguf --bank Q5_K=b_q5.gguf --bank Q6_K=b_q6.gguf
       --budget-gib 23 --kld-base fitness_q8.kld --fitness-corpus fitness.txt --perplexity llama-perplexity
       --work WORK --state evo_state.json --out-genome genome.json
(WORK/cand-00002-of-00002.gguf must already hold the PLE shard: gguf_stitch.py ple-shard, or a hardlink to it)
"""
import argparse, json, os, random, re, subprocess, sys, time

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import gguf_stitch as gs  # noqa: E402

GIB = 1024 ** 3
_KLD_RE = re.compile(r'^Mean\s+KLD:\s+([0-9.eE+-]+)', re.M)
_TOP_RE = re.compile(r'^Same top p:\s+([0-9.]+)', re.M)


def hotness_order(experts, hot):
    """Expert tensors sorted hottest layer first; down before gate/up inside a layer (down showed the largest
    per-tensor KLD in the DP sensitivity data)."""
    def key(name):
        layer = int(name.split('.')[1])
        kind = name.split('.')[2]
        return (-float(hot.get(str(layer), 0.0)), {'ffn_down_exps': 0, 'ffn_gate_exps': 1, 'ffn_up_exps': 2}[kind])
    return sorted(experts, key=key)


def plan_genome(plan_path, banks, levels, budget):
    """The largest exact-DP plan (research/obliterated_dp_quant_plan.json, measured 0.0425 KLD at 20.5 GiB and
    0.0223 at 29.4 GiB) that fits the budget, as a genome over banks.experts; None when no plan fits. The plans
    also cover the blk.40 MTP layer, which the pinned Q8_0 lacks; those entries are dropped."""
    with open(plan_path, encoding='utf-8') as f:
        plans = json.load(f)['plans']
    best = None
    for key, p in sorted(plans.items()):
        g = {}
        for lv, names in p.get('routed_experts_by_type', {}).items():
            for n in names:
                if n in banks.experts and lv in levels:
                    g[n] = lv
        if len(g) != len(banks.experts) or banks.core_bytes(g) > budget:
            continue
        if best is None or banks.core_bytes(g) > banks.core_bytes(best[1]):
            best = (key, g)
    return best


def seed_genome(banks, levels, budget, hot, start=None):
    """Raise tensors one level at a time in hotness order, from `start` (default all lowest level), while the
    budget allows."""
    genome = dict(start) if start else {n: levels[0] for n in banks.experts}
    if banks.core_bytes(genome) > budget:
        raise ValueError(f'budget {budget / GIB:.2f} GiB is below the start genome '
                         f'({banks.core_bytes(genome) / GIB:.2f} GiB)')
    order = hotness_order(banks.experts, hot)
    raised = True
    while raised:
        raised = False
        for n in order:
            i = levels.index(genome[n])
            if i + 1 < len(levels):
                trial = dict(genome, **{n: levels[i + 1]})
                if banks.core_bytes(trial) <= budget:
                    genome = trial
                    raised = True
    return genome


def mutate(genome, banks, levels, budget, rng, max_switches=3, tries=200):
    """Level-switch mutation: 1..max_switches times raise one tensor and lower another, keeping the budget."""
    child = dict(genome)
    for _ in range(rng.randint(1, max_switches)):
        for _ in range(tries):
            up = rng.choice(banks.experts)
            down = rng.choice(banks.experts)
            iu, idn = levels.index(child[up]), levels.index(child[down])
            if up == down or iu + 1 >= len(levels) or idn == 0:
                continue
            trial = dict(child, **{up: levels[iu + 1], down: levels[idn - 1]})
            if banks.core_bytes(trial) <= budget:
                child = trial
                break
    return child


class KLDFitness:
    def __init__(self, a, banks):
        self.a, self.banks = a, banks
        self.cand = os.path.join(a.work, 'cand-00001-of-00002.gguf')
        self.evals = 0

    def __call__(self, genome, chunks):
        self.banks.stitch(genome, self.cand)
        cmd = [self.a.perplexity, '-m', self.cand, '-f', self.a.fitness_corpus, '--chunks', str(chunks),
               '--kl-divergence-base', self.a.kld_base, '--kl-divergence', *self.a.llama_args.split()]
        t0 = time.time()
        res = subprocess.run(cmd, capture_output=True, text=True, errors='replace')
        out = res.stdout + res.stderr
        m = _KLD_RE.search(out)
        if res.returncode != 0 or not m:
            raise RuntimeError(f'llama-perplexity failed (rc={res.returncode}): {out[-800:]}')
        self.evals += 1
        top = _TOP_RE.search(out)
        return {'kld': float(m.group(1)), 'same_top_p': float(top.group(1)) if top else None,
                'seconds': round(time.time() - t0, 1)}


def search(banks, levels, budget, fitness, *, generations, offspring, chunks_fast, chunks_full, seed, state_path,
           start_genome, log=print):
    rng = random.Random(seed)
    state = None
    if state_path and os.path.isfile(state_path):
        with open(state_path, encoding='utf-8') as f:
            state = json.load(f)
        if state.get('budget') != budget or state.get('levels') != levels:
            state = None
    if state is None:
        parent = start_genome
        state = {'budget': budget, 'levels': levels, 'generation': 0, 'parent': parent,
                 'parent_fit': fitness(parent, chunks_full), 'history': []}
    for g in range(state['generation'], generations):
        rng.seed(seed * 7919 + g)
        parent = state['parent']
        kids = [mutate(parent, banks, levels, budget, rng) for _ in range(offspring)]
        fast = [(fitness(k, chunks_fast)['kld'], i) for i, k in enumerate(kids)]
        fast.sort()
        best = None
        for _, i in fast[:2]:
            f = fitness(kids[i], chunks_full)
            if best is None or f['kld'] < best[0]['kld']:
                best = (f, kids[i])
        improved = best is not None and best[0]['kld'] < state['parent_fit']['kld']
        if improved:
            state['parent'], state['parent_fit'] = best[1], best[0]
        state['generation'] = g + 1
        state['history'].append({'generation': g + 1, 'parent_kld': state['parent_fit']['kld'], 'improved': improved,
                                 'core_gib': round(banks.core_bytes(state['parent']) / GIB, 3)})
        log(json.dumps(state['history'][-1]))
        if state_path:
            tmp = state_path + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(state, f)
            os.replace(tmp, state_path)
    return state


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True, help='Q8_0 GGUF (supplies Q8_0 experts and every other tensor)')
    ap.add_argument('--bank', action='append', default=[], help='LEVEL=path from gguf_stitch.py bank')
    ap.add_argument('--levels', default='IQ4_XS,Q5_K,Q6_K,Q8_0')
    ap.add_argument('--budget-gib', type=float, required=True, help='shard-1 (core, no PLE) size budget')
    ap.add_argument('--hotness', default=None, help='JSON {layer: routing concentration}')
    ap.add_argument('--seed-plan', default=None, help='DP plan JSON; the largest plan under budget seeds the search')
    ap.add_argument('--kld-base', required=True)
    ap.add_argument('--fitness-corpus', required=True)
    ap.add_argument('--perplexity', required=True)
    ap.add_argument('--llama-args', default='-c 512 -ngl 99 -fa on')
    ap.add_argument('--work', required=True)
    ap.add_argument('--generations', type=int, default=16)
    ap.add_argument('--offspring', type=int, default=6)
    ap.add_argument('--chunks-fast', type=int, default=4)
    ap.add_argument('--chunks-full', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--state', required=True)
    ap.add_argument('--out-genome', required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.work, exist_ok=True)
    levels = a.levels.split(',')
    banks = gs.Banks(a.base, dict(x.split('=', 1) for x in a.bank))
    budget = int(a.budget_gib * GIB)
    hot = json.load(open(a.hotness, encoding='utf-8')) if a.hotness else {}
    plan = plan_genome(a.seed_plan, banks, levels, budget) if a.seed_plan else None
    print(f'[evopress] seed: {"DP plan " + plan[0] if plan else "all " + levels[0]} + hotness raises', flush=True)
    start = seed_genome(banks, levels, budget, hot, start=plan[1] if plan else None)
    fit = KLDFitness(a, banks)
    state = search(banks, levels, budget, fit, generations=a.generations, offspring=a.offspring,
                   chunks_fast=a.chunks_fast, chunks_full=a.chunks_full, seed=a.seed, state_path=a.state,
                   start_genome=start, log=lambda s: print(f'[evopress] {s}', flush=True))
    counts = {}
    for lv in state['parent'].values():
        counts[lv] = counts.get(lv, 0) + 1
    out = {'genome': state['parent'], 'fitness': state['parent_fit'], 'level_counts': counts,
           'core_gib': banks.core_bytes(state['parent']) / GIB, 'evals': fit.evals, 'history': state['history']}
    with open(a.out_genome, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in ('fitness', 'level_counts', 'core_gib', 'evals')}), flush=True)


if __name__ == '__main__':
    main()
