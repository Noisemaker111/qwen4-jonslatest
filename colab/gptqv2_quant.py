"""GPTQv2 (asymmetric calibration, arXiv:2504.02692) for the routed experts of a quantized GGUF.

Plain GPTQ (colab/gptq_quant.py) rounds each expert W to minimise ||X W^T - X Q^T|| on the teacher's inputs X.
At inference the quantized model feeds the expert its OWN inputs X~ (earlier layers are quantized too), so
GPTQv2 minimises the asymmetric error ||X W^T - X~ Q^T||. With H = X~^T X~ and G = X~^T (X - X~):

    ||X W^T - X~ Q^T||^2 = tr((W' - Q) H (W' - Q)^T) + const,   W' = W + W G^T H^-1

so GPTQv2 is exactly GPTQ with the student Hessian H and the shifted target W'. That is what this tool runs,
reusing gptq_quant's codecs, Cholesky GPTQ and packing; only the statistics differ. Rows are paired per
(token, expert) between a teacher dump (Q8_0 model) and a student dump (the model being quantized, with every
earlier layer already in its final form), both made by the Q4_HDUMP llama-imatrix patch on the same corpus.
--asym-alpha scales the correction (0 = GPTQ on the student Hessian).

usage: python gptqv2_quant.py --q8 Q8.gguf --ud TEMPLATE-00001-of-00002.gguf --hdump-teacher DIR
       --hdump-student DIR --out OUT-00001-of-00002.gguf --layers 0-9 [--damp 1.0 --prior 256 --asym-alpha 1.0]
--out must already be a byte copy of --ud (the block driver copies it once); tensors are rewritten in place.
"""
import argparse, hashlib, json, os, sys, time

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import gptq_quant as gq  # noqa: E402  (also puts gguf-py on sys.path)
import gguf  # noqa: E402

torch = gq.torch
T = gq.T
QK = gq.QK
N_USED = 8
IN_WIDTH = 2048
DOWN_WIDTH = 512


def pair_in_rows(ids_t, ids_s):
    """Rows of the shared gate/up input are one per token in both dumps; a (token, expert) pair counts when
    both models route the token to that expert. Returns (token_idx, expert) arrays."""
    if len(ids_t) != len(ids_s):
        raise ValueError(f'teacher/student token counts differ ({len(ids_t)} vs {len(ids_s)}): dumps are not '
                         'from the same corpus and context size')
    n, k = ids_t.shape
    tok = np.repeat(np.arange(n), k)
    e_t = ids_t.reshape(-1)
    member = (ids_s[tok] == e_t[:, None]).any(1)
    return tok[member], e_t[member]


def pair_down_rows(ids_t, ids_s, n_used=N_USED):
    """Down-projection rows are one per routed (token, expert) in routing order. Returns row indices into the
    teacher and student dumps for the (token, expert) pairs present in both."""
    if len(ids_t) != len(ids_s) or len(ids_t) % n_used:
        raise ValueError(f'down dumps misaligned: {len(ids_t)} vs {len(ids_s)} rows (n_used={n_used})')
    e_t = ids_t.reshape(-1)
    e_s = ids_s.reshape(-1)
    tok = np.arange(len(e_t)) // n_used
    key_t = tok.astype(np.int64) * 65536 + e_t
    key_s = tok.astype(np.int64) * 65536 + e_s
    _, it, is_ = np.intersect1d(key_t, key_s, assume_unique=True, return_indices=True)
    return it, is_, e_t[it]


def asym_stats(Xt_src, Xs_src, idx_t, idx_s, experts, train, n_exp, prior, damp, dev):
    """Per-expert student Hessian H and cross term G = Xs^T (Xt - Xs) over the paired training rows
    (pair p = teacher row Xt_src[idx_t[p]], student row Xs_src[idx_s[p]], expert experts[p]); each shrunk toward
    the all-pair value with `prior` pseudo-rows like gptq_quant.expert_H. Rows are gathered one expert at a time,
    so memory stays at the dump size instead of 8x it."""
    d = Xs_src.shape[1]
    H = torch.zeros(n_exp, d, d, device=dev)
    G = torch.zeros(n_exp, d, d, device=dev)
    cnt = torch.zeros(n_exp, device=dev)
    sel = np.nonzero(train)[0]
    order = sel[np.argsort(experts[sel], kind='stable')]
    bounds = np.searchsorted(experts[order], np.arange(n_exp + 1))
    for e in range(n_exp):
        rows = order[bounds[e]:bounds[e + 1]]
        if len(rows) == 0:
            continue
        xs = torch.from_numpy(Xs_src[idx_s[rows]]).to(dev).float()
        dx = torch.from_numpy(Xt_src[idx_t[rows]]).to(dev).float() - xs
        H[e] = xs.T @ xs
        G[e] = xs.T @ dx
        cnt[e] = len(rows)
        del xs, dx
    total = max(float(cnt.sum()), 1.0)
    Hall = H.sum(0) / total
    Gall = G.sum(0) / total
    H.add_(Hall, alpha=prior).div_((cnt + prior)[:, None, None])
    G.add_(Gall, alpha=prior).div_((cnt + prior)[:, None, None])
    idx = torch.arange(d, device=dev)
    H[:, idx, idx] += damp * H.diagonal(dim1=1, dim2=2).mean(1)[:, None]
    return H, G, cnt


def shifted_target(W, H, G, alpha):
    """W' = W + alpha * W G^T H^-1 (batched over experts). H is symmetric positive definite after damping."""
    if alpha == 0:
        return W
    L = torch.linalg.cholesky(H)
    WG = torch.bmm(W, G.transpose(1, 2))                           # [E, R, C]
    corr = torch.cholesky_solve(WG.transpose(1, 2), L).transpose(1, 2)  # (H^-1 (W G^T)^T)^T = W G^T H^-1
    return W + alpha * corr


def asym_err(W, Q, held):
    """held-out relative asymmetric error ||Xt W^T - Xs Q^T|| / ||Xt W^T|| over the held pairs of these experts.
    held = (xt, xs, experts_local) already on the device, experts_local indexing W's first dim."""
    xt, xs, ex = held
    num = den = 0.0
    for e in range(W.shape[0]):
        m = ex == e
        if bool(m.any()):
            y = xt[m].float() @ W[e].T
            num += float(((y - xs[m].float() @ Q[e].T) ** 2).sum())
            den += float((y ** 2).sum())
    return num / max(den, 1e-30)


def sha_bytes(buf):
    return hashlib.sha256(memoryview(np.ascontiguousarray(buf).reshape(-1))).hexdigest()


def recipe_key(a, layers):
    parts = [gq.file_fingerprint(a.q8), gq.file_fingerprint(a.ud), a.hdump_teacher_id or '', a.hdump_student_id or '',
             f'layers={layers[0]}-{layers[-1]}', f'damp={a.damp}', f'prior={a.prior}', f'alpha={a.asym_alpha}',
             f'held={a.held_frac}', 'gptqv2_v1']
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--q8', required=True)
    ap.add_argument('--ud', required=True, help='type/scale template (the stitched EvoPress shard 1)')
    ap.add_argument('--hdump-teacher', required=True)
    ap.add_argument('--hdump-student', required=True)
    ap.add_argument('--hdump-teacher-id', default=None, help='teacher dump identity for the recipe key')
    ap.add_argument('--hdump-student-id', default=None, help='student dump identity for the recipe key')
    ap.add_argument('--out', required=True)
    ap.add_argument('--layers', required=True)
    ap.add_argument('--kinds', default='gate,up,down')
    ap.add_argument('--device', default='cuda' if (torch is not None and torch.cuda.is_available()) else 'cpu')
    ap.add_argument('--prior', type=float, default=256)
    ap.add_argument('--damp', type=float, default=1.0)
    ap.add_argument('--asym-alpha', type=float, default=1.0)
    ap.add_argument('--held-frac', type=float, default=0.1)
    ap.add_argument('--chunk', type=int, default=32)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--dry', action='store_true', help='evaluate asymmetric held-out error only, do not write --out')
    a = ap.parse_args(argv)
    dev = a.device
    lo, hi = (int(x) for x in a.layers.split('-'))
    layers = list(range(lo, hi + 1))
    kinds = [k for k in a.kinds.split(',') if k]
    if not a.dry and (not os.path.isfile(a.out) or os.path.getsize(a.out) != os.path.getsize(a.ud)):
        raise FileNotFoundError(f'--out {a.out} must be a byte copy of --ud {a.ud}')
    key = recipe_key(a, layers)
    manifest_path = a.out + f'.gptqv2.L{lo}-{hi}.json'
    done = {}
    if not a.dry and os.path.isfile(manifest_path):
        with open(manifest_path, encoding='utf-8') as mf:
            m = json.load(mf)
        if m.get('recipe_key') == key:
            done = dict(m.get('completed_tensors') or {})
    print(f'[gptqv2] recipe_key={key} layers={a.layers} alpha={a.asym_alpha} damp={a.damp} prior={a.prior} '
          f'dry={a.dry} resume={len(done)}', flush=True)

    q8 = {t.name: t for t in gguf.GGUFReader(a.q8).tensors}
    ud = {t.name: t for t in gguf.GGUFReader(a.ud).tensors}
    out = None if a.dry else np.memmap(a.out, dtype=np.uint8, mode='r+')
    report = []
    rng = np.random.default_rng(0)
    for L in layers:
        t0 = time.time()
        paths = {s: {k: os.path.join(d, f'L{L}_{k}.bin') for k in ('in', 'down')}
                 for s, d in (('t', a.hdump_teacher), ('s', a.hdump_student))}
        for s in paths.values():
            for p in s.values():
                if not os.path.isfile(p) or os.path.getsize(p) == 0:
                    raise FileNotFoundError(f'missing dump {p}')
        ids_t, X_t = gq.read_dump(paths['t']['in'], IN_WIDTH, N_USED)
        ids_s, X_s = gq.read_dump(paths['s']['in'], IN_WIDTH, N_USED)
        tok, ex_in = pair_in_rows(ids_t, ids_s)
        held_tok = rng.random(len(ids_t)) < a.held_frac
        held_in = held_tok[tok]
        dids_t, D_t = gq.read_dump(paths['t']['down'], DOWN_WIDTH, 1)
        dids_s, D_s = gq.read_dump(paths['s']['down'], DOWN_WIDTH, 1)
        rt, rs, ex_dn = pair_down_rows(dids_t.reshape(-1), dids_s.reshape(-1))
        held_dn = held_tok[rt // N_USED]
        agree = len(tok) / max(1, ids_t.size)
        print(f'layer {L}: {len(ids_t)} tokens, routing agreement {agree:.3f}, paired down rows {len(rt)}', flush=True)
        stats_cache = {}
        for kind in kinds:
            name = f'blk.{L}.ffn_{kind}_exps.weight'
            tu = ud[name]
            codec = gq.CODECS.get(T(tu.tensor_type))
            off, nbytes = int(tu.data_offset), int(tu.n_bytes)
            if codec is None:
                print(f'{name}: {T(tu.tensor_type).name} kept', flush=True)
                continue
            if out is not None and name in done and sha_bytes(out[off:off + nbytes]) == done[name]:
                print(f'{name}: already done, skipped', flush=True)
                continue
            src = 'down' if kind == 'down' else 'in'
            n_exp = int(tu.shape[2]) if len(tu.shape) >= 3 else 256
            if src not in stats_cache:
                stats_cache = {}
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if src == 'in':
                    Xt_src, Xs_src, it_, is_, exs, held = X_t, X_s, tok, tok, ex_in, held_in
                else:
                    Xt_src, Xs_src, it_, is_, exs, held = D_t, D_s, rt, rs, ex_dn, held_dn
                H, G, cnt = asym_stats(Xt_src, Xs_src, it_, is_, exs, ~held, n_exp, a.prior, a.damp, dev)
                hp = np.nonzero(held)[0]
                held_dev = (torch.from_numpy(Xt_src[it_[hp]]).to(dev), torch.from_numpy(Xs_src[is_[hp]]).to(dev),
                            torch.from_numpy(exs[hp]).to(dev))
                stats_cache[src] = (H, G, cnt, held_dev)
            H, G, cnt, held_dev = stats_cache[src]
            rows, cols = int(tu.shape[1]), int(tu.shape[0])
            blocks_all = np.asarray(tu.data).reshape(n_exp, rows * cols // QK, codec.block_bytes)
            q8_all = np.asarray(q8[name].data)
            new_all = np.empty_like(blocks_all)
            e_plain = e_new = 0.0
            for e0 in range(0, n_exp, a.chunk):
                es = range(e0, min(e0 + a.chunk, n_exp))
                W = gq.q8_dequant_batch(q8_all[e0:e0 + len(es)], len(es), rows, cols, dev)
                blocks = blocks_all[e0:e0 + len(es)].reshape(-1, codec.block_bytes)
                S = torch.from_numpy(codec.scales(blocks)).to(dev)
                S = S.view(len(es), rows, cols // codec.sub).repeat_interleave(codec.sub, 2)
                M = None
                if hasattr(codec, 'mins'):
                    M = torch.from_numpy(codec.mins(blocks)).to(dev)
                    M = M.view(len(es), rows, cols // codec.sub).repeat_interleave(codec.sub, 2)
                Hc, Gc = H[e0:e0 + len(es)], G[e0:e0 + len(es)]
                Wp = shifted_target(W, Hc, Gc, a.asym_alpha)
                U = gq.upper_chol_inv(Hc)
                Q, gidx, sg = gq.gptq(Wp, S, U, codec, M=M)
                newb = codec.pack(blocks, gidx.cpu().numpy().reshape(len(blocks), -1),
                                  sg.cpu().numpy().astype(np.uint8).reshape(len(blocks), -1))
                if a.check and e0 == 0:
                    dq = gq.dequantize(newb[:rows * cols // QK], codec.qtype).reshape(rows, cols)
                    err = np.abs(dq - Q[0].cpu().numpy()).max() / np.abs(dq).max()
                    assert err < 1e-3, f'{name}: packed bytes decode differently (rel {err:.2e})'
                new_all[e0:e0 + len(es)] = newb.reshape(len(es), -1, codec.block_bytes)
                xt_h, xs_h, ex_h = held_dev
                inside = (ex_h >= e0) & (ex_h < e0 + len(es))
                part = (xt_h[inside], xs_h[inside], ex_h[inside] - e0)
                A = torch.from_numpy(gq.dequantize(blocks, codec.qtype).reshape(len(es), rows, cols)).to(dev)
                e_plain += asym_err(W, A, part) * len(es)
                e_new += asym_err(W, Q, part) * len(es)
                del W, Wp, S, M, U, Q, A
            raw = np.ascontiguousarray(new_all).reshape(-1)
            if out is not None:
                out[off:off + raw.nbytes] = raw
                out.flush()
                done[name] = hashlib.sha256(memoryview(raw)).hexdigest()
                gq._write_json_atomic(manifest_path, {'recipe_key': key, 'layers': a.layers, 'complete': False,
                                                      'completed_tensors': done})
            msg = (f'{name} {codec.qtype.name} asym held-out error template {e_plain / n_exp:.5f} -> gptqv2 '
                   f'{e_new / n_exp:.5f} (x{e_plain / max(e_new, 1e-12):.2f}), rows/expert min {int(cnt.min())} '
                   f'median {int(cnt.median())}')
            print(msg, flush=True)
            report.append({'tensor': name, 'type': codec.qtype.name, 'err_template': e_plain / n_exp,
                           'err_gptqv2': e_new / n_exp, 'rows_min': int(cnt.min()), 'rows_median': int(cnt.median())})
        del X_t, X_s, D_t, D_s, stats_cache
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f'layer {L} done in {time.time() - t0:.0f} s', flush=True)
    if out is not None:
        out.flush()
        del out
    expected = [f'blk.{L}.ffn_{k}_exps.weight' for L in layers for k in kinds
                if gq.CODECS.get(T(ud[f'blk.{L}.ffn_{k}_exps.weight'].tensor_type)) is not None]
    if a.dry:
        print(json.dumps({'dry': True, 'layers': a.layers, 'alpha': a.asym_alpha, 'damp': a.damp,
                          'prior': a.prior, 'report': report}), flush=True)
        return report
    missing = [n for n in expected if n not in done]
    gq._write_json_atomic(manifest_path, {'recipe_key': key, 'layers': a.layers, 'complete': not missing,
                                          'missing': missing, 'completed_tensors': done, 'report': report})
    if missing:
        raise RuntimeError(f'gptqv2 incomplete: {len(missing)} tensors missing')
    print(f'[gptqv2] COMPLETE layers={a.layers} tensors={len(done)} manifest={manifest_path}', flush=True)


if __name__ == '__main__':
    main()
