"""Build the candidate pool for expert-balanced calibration (colab/ebss_select.py).

Candidates are (a) the teacher's own continuations, sampled by a running llama-server from short prefixes of the
calibration corpus (MoEQuant's self-sampling: text on the model's own distribution reaches experts that curated
text rarely routes to), and (b) the corpus documents themselves. Every document is tokenized with the model's
tokenizer.json so ebss_select can map routed rows back to documents.

usage: python ebss_generate.py --corpus calib.txt --server http://127.0.0.1:8090 --tokenizer tokenizer.json
       --gen-tokens 393216 --out-jsonl pool.jsonl --out-txt pool.txt [--parallel 16 --n-predict 448]
"""
import argparse, concurrent.futures, json, random, time, urllib.request

SEP = '\n\n'


def split_docs(text, max_chars=6000, min_chars=200):
    docs = []
    for block in text.split(SEP):
        block = block.strip()
        while len(block) > max_chars:
            cut = block.rfind('\n', 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            docs.append(block[:cut])
            block = block[cut:].strip()
        if len(block) >= min_chars:
            docs.append(block)
    return docs


def complete(server, prompt, n_predict, seed, temperature, timeout=600):
    body = json.dumps({'prompt': prompt, 'n_predict': n_predict, 'temperature': temperature, 'top_p': 0.95,
                       'seed': seed, 'cache_prompt': False}).encode()
    req = urllib.request.Request(server.rstrip('/') + '/completion', data=body,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    return out.get('content', ''), int(out.get('tokens_predicted') or 0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--server', required=True)
    ap.add_argument('--tokenizer', required=True, help='tokenizer.json of the model')
    ap.add_argument('--gen-tokens', type=int, required=True, help='self-sampled tokens to generate')
    ap.add_argument('--n-predict', type=int, default=448)
    ap.add_argument('--prefix-chars', type=int, default=240)
    ap.add_argument('--parallel', type=int, default=16)
    ap.add_argument('--temperature', type=float, default=0.8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out-jsonl', required=True)
    ap.add_argument('--out-txt', required=True)
    a = ap.parse_args(argv)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    corpus_docs = split_docs(open(a.corpus, encoding='utf-8').read())
    rng = random.Random(a.seed)
    n_req = max(1, a.gen_tokens // a.n_predict)
    prompts = [rng.choice(corpus_docs)[:a.prefix_chars] for _ in range(n_req)]
    t0 = time.time()
    gen, done_tokens = [], 0
    with concurrent.futures.ThreadPoolExecutor(a.parallel) as pool:
        futs = {pool.submit(complete, a.server, p, a.n_predict, a.seed * 1_000_003 + i, a.temperature): p
                for i, p in enumerate(prompts)}
        for k, f in enumerate(concurrent.futures.as_completed(futs)):
            text, n = f.result()
            done_tokens += n
            if text.strip():
                gen.append(futs[f] + text)
            if k % 64 == 0:
                rate = done_tokens / max(time.time() - t0, 1e-3)
                print(f'[ebss_generate] {k + 1}/{n_req} requests, {done_tokens} tokens, {rate:.0f} tok/s', flush=True)
    docs = [{'text': t, 'source': 'self'} for t in gen] + [{'text': t, 'source': 'corpus'} for t in corpus_docs]
    rng.shuffle(docs)
    lens = [len(e.ids) for e in tok.encode_batch([d['text'] for d in docs], add_special_tokens=False)]
    with open(a.out_jsonl, 'w', encoding='utf-8') as f:
        for d, n in zip(docs, lens):
            f.write(json.dumps({**d, 'n_tokens': n}) + '\n')
    with open(a.out_txt, 'w', encoding='utf-8') as f:
        f.write(SEP.join(d['text'] for d in docs))
    sep_tokens = len(tok.encode('a' + SEP + 'b', add_special_tokens=False).ids) - \
        len(tok.encode('a', add_special_tokens=False).ids) - len(tok.encode('b', add_special_tokens=False).ids)
    summary = {'self_docs': len(gen), 'corpus_docs': len(corpus_docs), 'pool_tokens': sum(lens),
               'generated_tokens': done_tokens, 'sep_tokens': sep_tokens, 'seconds': round(time.time() - t0, 1)}
    print(json.dumps(summary), flush=True)
    with open(a.out_jsonl + '.summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)


if __name__ == '__main__':
    main()
