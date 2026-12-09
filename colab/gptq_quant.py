"""Output-aware rounding (GPTQ with the i-quant codebooks) for the routed experts of Unsloth's UD-IQ2_XXS.
Keeps Unsloth's file layout, tensor types and scales (d and the 4-bit sub-scales); only the grid and sign bits of the
expert tensors change. Truth = Q8_0 weights. H per expert = E[x x^T] over the tokens routed to it (from the Q4_HDUMP
imatrix dump), shrunk toward the layer-wide H. Every tensor reports held-out output error vs Unsloth's, so the gain
is visible while it runs.
usage: python gptq_quant.py --q8 Q8_0-00001.gguf --ud UD-IQ2_XXS-00001.gguf --hdump DIR --out OUT-00001.gguf
       [--layers 0-39] [--device cuda] [--prior 256] [--damp 0.01] [--check]"""
import argparse, gc, hashlib, json, os, shutil, sys, time
import numpy as np
try:
    import torch
except ImportError:
    torch = None

here = os.path.dirname(os.path.abspath(__file__))
for p in ('/content/llama.cpp/gguf-py', os.path.join(here, '..', 'src', 'llama.cpp-59b716523', 'gguf-py')):
    if os.path.isdir(p):
        sys.path.insert(0, p)
import gguf
from gguf.quants import IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_NL, IQ4_XS, Q4_K, dequantize

T = gguf.GGMLQuantizationType
QK = 256


class Codec:
    """one i-quant type: codebook, sign rule, where the scales live, and how a 256-weight block is packed"""
    def __init__(self, qtype, cls, block_bytes, sub, width, parity, mult):
        cls.init_grid()
        self.qtype, self.cls, self.block_bytes = qtype, cls, block_bytes
        self.sub = sub            # weights per scale
        self.width = width        # weights per grid entry (8, or 4 for IQ3_XXS)
        self.parity = parity      # 7-bit sign index with an even number of negatives
        self.mult = mult          # scale = d * (0.5 + s) * mult
        self.grid = torch.from_numpy(cls.grid.reshape(-1, width).astype(np.float32))

    def scales(self, blocks):
        """blocks [n, block_bytes] uint8 -> per-weight-group scale [n, 256 / sub] float32"""
        d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
        if self.qtype in (T.IQ2_XXS, T.IQ3_XXS):
            off = 2 if self.qtype == T.IQ2_XXS else 2 + QK // 4
            u = blocks[:, off:off + 64].copy().view(np.uint32)
            s = (u[:, 1::2] >> 28) if self.qtype == T.IQ2_XXS else (u >> 28)
        else:
            raw = blocks[:, self.block_bytes - 8:]
            s = np.stack([raw & 15, raw >> 4], -1).reshape(len(blocks), 16)
        return d * (0.5 + s.astype(np.float32)) * self.mult

    def pack(self, blocks, idx, signs):
        """write new grid indices and sign bytes into a copy of Unsloth's blocks.
        idx: [n, 32] (8-wide) or [n, 64] (4-wide) int; signs: [n, 32] uint8 (bit i = weight i negative)"""
        b = blocks.copy()
        n = len(b)
        if self.qtype == T.IQ2_XXS:
            u = b[:, 2:].view(np.uint32).reshape(n, 8, 2)
            g = idx.reshape(n, 8, 4).astype(np.uint32)
            u[..., 0] = g[..., 0] | g[..., 1] << 8 | g[..., 2] << 16 | g[..., 3] << 24
            s = (signs.reshape(n, 8, 4) & 0x7F).astype(np.uint32)
            u[..., 1] = (u[..., 1] & 0xF0000000) | s[..., 0] | s[..., 1] << 7 | s[..., 2] << 14 | s[..., 3] << 21
        elif self.qtype == T.IQ2_XS:
            q = b[:, 2:66].view(np.uint16)
            q[:] = (idx.astype(np.uint16) & 511) | ((signs & 0x7F).astype(np.uint16) << 9)
        elif self.qtype == T.IQ2_S:
            b[:, 2:34] = (idx & 255).astype(np.uint8)
            b[:, 34:66] = signs
            hi = (idx >> 8).astype(np.uint8).reshape(n, 8, 4)
            b[:, 66:74] = hi[..., 0] | hi[..., 1] << 2 | hi[..., 2] << 4 | hi[..., 3] << 6
        elif self.qtype == T.IQ3_XXS:
            b[:, 2:66] = idx.astype(np.uint8)
            u = b[:, 66:98].view(np.uint32)
            s = (signs.reshape(n, 8, 4) & 0x7F).astype(np.uint32)
            u[:] = (u & 0xF0000000) | s[..., 0] | s[..., 1] << 7 | s[..., 2] << 14 | s[..., 3] << 21
        return b


class ScalarIQ4XSCodec:
    """IQ4_XS: scalar 16-level non-linear codebook (IQ4_NL.kvalues), 8 sub-blocks of 32 weights per 136-byte block."""
    def __init__(self):
        self.qtype = T.IQ4_XS
        self.block_bytes = 136
        self.sub = 32
        self.width = 1
        self.scalar = True
        self.kvalues = torch.tensor(IQ4_NL.kvalues, dtype=torch.float32)

    def scales(self, blocks):
        """blocks [n, 136] uint8 -> per-32-weight sub-block scale [n, 8] float32 (signed)."""
        n = len(blocks)
        d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
        scales_h = blocks[:, 2:4].copy().view(np.uint16)
        scales_l = blocks[:, 4:8]
        sl = (scales_l.reshape(n, 4, 1) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2)).reshape(n, 8) & np.uint8(0x0F)
        sh = (scales_h.reshape(n, 1) >> np.array([2 * i for i in range(8)], dtype=np.uint16).reshape(1, 8)).astype(np.uint8) & np.uint8(0x03)
        sc = (sl | (sh << np.uint8(4))).astype(np.int8) - np.int8(32)
        return d * sc.astype(np.float32)

    def pack(self, blocks, idx, signs=None):
        """idx: [n, 256] uint8/int in 0..15 -> pack low/high nibbles into bytes 8..136."""
        b = blocks.copy()
        n = len(b)
        q = idx.reshape(n, 8, 2, 16).astype(np.uint8) & np.uint8(0x0F)
        b[:, 8:136] = (q[:, :, 0, :] | (q[:, :, 1, :] << np.uint8(4))).reshape(n, 128)
        return b


class ScalarQ5KCodec:
    """Q5_K: uniform 5-bit affine codebook (q in 0..31, w = s*q - m), 8 sub-blocks of 32 weights per 176-byte block."""
    def __init__(self):
        self.qtype = T.Q5_K
        self.block_bytes = 176
        self.sub = 32
        self.width = 1
        self.scalar = True
        self.kvalues = torch.arange(0, 32, dtype=torch.float32)

    def scales(self, blocks):
        """blocks [n, 176] uint8 -> per-32-weight sub-block scale [n, 8] float32."""
        d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
        sc, _ = Q4_K.get_scale_min(blocks[:, 4:16].copy())
        return d * sc.astype(np.float32)

    def mins(self, blocks):
        """blocks [n, 176] uint8 -> per-32-weight sub-block min offset [n, 8] float32 (dequant = s*q - m)."""
        dmin = blocks[:, 2:4].copy().view(np.float16).astype(np.float32)
        _, m = Q4_K.get_scale_min(blocks[:, 4:16].copy())
        return dmin * m.astype(np.float32)

    def pack(self, blocks, idx, signs=None):
        """idx: [n, 256] uint8/int in 0..31 -> pack qh (bytes 16..48) and qs (bytes 48..176)."""
        b = blocks.copy()
        n = len(b)
        q = idx.reshape(n, 256).astype(np.uint8) & np.uint8(0x1F)
        q_lo = (q & np.uint8(0x0F)).reshape(n, 4, 2, 32)
        b[:, 48:176] = (q_lo[:, :, 0, :] | (q_lo[:, :, 1, :] << np.uint8(4))).reshape(n, 128)
        q_hi = ((q >> np.uint8(4)) & np.uint8(0x01)).reshape(n, 8, 32)
        shifts = np.arange(8, dtype=np.uint8).reshape(1, 8, 1)
        b[:, 16:48] = np.bitwise_or.reduce(q_hi << shifts, axis=1)
        return b


class ScalarQ6KCodec:
    """Q6_K: uniform 6-bit symmetric codebook (-32..31), 16 sub-blocks of 16 weights per 210-byte block."""
    def __init__(self):
        self.qtype = T.Q6_K
        self.block_bytes = 210
        self.sub = 16
        self.width = 1
        self.scalar = True
        self.kvalues = torch.arange(-32, 32, dtype=torch.float32)

    def scales(self, blocks):
        """blocks [n, 210] uint8 -> per-16-weight sub-block scale [n, 16] float32 (signed)."""
        scales = blocks[:, 192:208].copy().view(np.int8).astype(np.float32)
        d = blocks[:, 208:210].copy().view(np.float16).astype(np.float32)
        return d * scales

    def pack(self, blocks, idx, signs=None):
        """idx: [n, 256] uint8/int in 0..63 -> pack ql (bytes 0..128) and qh (bytes 128..192)."""
        b = blocks.copy()
        n = len(b)
        q = idx.reshape(n, 256).astype(np.uint8) & np.uint8(0x3F)
        q_lo = (q & np.uint8(0x0F)).reshape(n, 2, 2, 64)
        b[:, :128] = (q_lo[:, :, 0, :] | (q_lo[:, :, 1, :] << np.uint8(4))).reshape(n, 128)
        q_hi = ((q >> np.uint8(4)) & np.uint8(0x03)).reshape(n, 2, 4, 32)
        b[:, 128:192] = (
            q_hi[:, :, 0, :]
            | (q_hi[:, :, 1, :] << np.uint8(2))
            | (q_hi[:, :, 2, :] << np.uint8(4))
            | (q_hi[:, :, 3, :] << np.uint8(6))
        ).reshape(n, 64)
        return b


CODECS = (
    {
        T.IQ2_XXS: Codec(T.IQ2_XXS, IQ2_XXS, 66, 32, 8, True, 0.25),
        T.IQ2_XS: Codec(T.IQ2_XS, IQ2_XS, 74, 16, 8, True, 0.25),
        T.IQ2_S: Codec(T.IQ2_S, IQ2_S, 82, 16, 8, False, 0.25),
        T.IQ3_XXS: Codec(T.IQ3_XXS, IQ3_XXS, 98, 32, 4, True, 0.5),
        T.IQ4_XS: ScalarIQ4XSCodec(),
        T.Q5_K: ScalarQ5KCodec(),
        T.Q6_K: ScalarQ6KCodec(),
    }
    if torch is not None
    else {}
)


def nearest(t, w, codec):
    """t: [N, 8] targets in grid units, w: [N, 8] error weights >= 0.
    Returns values [N, 8], grid indices [N, 8 / width], sign bytes [N] (exact best under the parity rule)."""
    grid = codec.grid.to(t.device)
    N = t.shape[0]
    at, neg = t.abs(), t < 0
    halves = 8 // codec.width
    cost, flip, best = [], [], []
    for h in range(halves):
        sl = slice(h * codec.width, (h + 1) * codec.width)
        a, ww = at[:, sl], w[:, sl]
        c = -2 * (ww * a) @ grid.T + ww @ (grid * grid).T  # [N, G] (constant term dropped)
        if codec.parity:
            f = (4 * (ww * a)[:, None, :] * grid[None]).amin(-1)  # [N, G] cheapest single flip
            flip.append(f)
        cost.append(c)
    odd = (neg.sum(1) % 2 == 1) if codec.parity else torch.zeros(N, dtype=torch.bool, device=t.device)
    if halves == 1:
        tot = cost[0] + (flip[0] * odd[:, None] if codec.parity else 0)
        gi = [tot.argmin(1)]
        flip_half = torch.zeros(N, dtype=torch.long, device=t.device)
    else:
        b0, b1 = cost[0].min(1), cost[1].min(1)
        f0 = (cost[0] + flip[0]).min(1)
        f1 = (cost[1] + flip[1]).min(1)
        use0 = (f0.values + b1.values) <= (b0.values + f1.values)
        g0 = torch.where(odd & use0, f0.indices, b0.indices)
        g1 = torch.where(odd & ~use0, f1.indices, b1.indices)
        gi = [g0, g1]
        flip_half = (~use0).long()
    mag = torch.cat([grid[g] for g in gi], 1)
    sign = torch.where(neg, -1.0, 1.0)
    if codec.parity:
        k = (4 * w * at * mag).view(N, halves, codec.width)
        k = k.gather(1, flip_half.view(N, 1, 1).expand(N, 1, codec.width)).squeeze(1).argmin(1) + flip_half * codec.width
        rows = odd.nonzero().squeeze(1)
        sign[rows, k[rows]] *= -1
    bits = ((sign < 0).to(torch.int32) << torch.arange(8, device=t.device)).sum(1)
    return sign * mag, torch.stack(gi, 1), bits


def gptq_scalar(W, S, U, codec, block=128, M=None):
    """Exact column-by-column scalar GPTQ for IQ4_XS, Q5_K (affine), and Q6_K codebooks."""
    E, R, C = W.shape
    W = W.clone()
    Q = torch.zeros_like(W)
    idx = torch.zeros(E, R, C, dtype=torch.long, device=W.device)
    kv = codec.kvalues.to(W.device)  # [K]
    # Midpoints between sorted kvalues for O(1) searchsorted lookup
    mids = 0.5 * (kv[:-1] + kv[1:])  # [K-1]
    for i1 in range(0, C, block):
        i2 = min(i1 + block, C)
        W1 = W[:, :, i1:i2]
        Z1 = torch.zeros_like(W1)
        for j in range(i2 - i1):
            col = i1 + j
            s = S[:, :, col]
            safe_s = torch.where(s == 0, torch.ones_like(s), s)
            if M is not None:
                m = M[:, :, col]
                t = (W1[:, :, j] + m) / safe_s
                gi = torch.bucketize(t, mids)
                q = torch.where(s == 0, -m, kv[gi] * s - m)
            else:
                t = W1[:, :, j] / safe_s
                gi = torch.bucketize(t, mids)
                q = torch.where(s == 0, torch.zeros_like(s), kv[gi] * s)
            Q[:, :, col] = q
            idx[:, :, col] = gi
            u_diag = U[:, col, col].unsqueeze(1)  # [E, 1]
            z = (W1[:, :, j] - q) / u_diag        # [E, R]
            Z1[:, :, j] = z
            if j + 1 < i2 - i1:
                W1[:, :, j + 1:] -= z.unsqueeze(2) * U[:, col, col + 1:i2].unsqueeze(1)
        if i2 < C:
            W[:, :, i2:] -= torch.bmm(Z1, U[:, i1:i2, i2:])
    return Q, idx, torch.zeros(E, R, C // 8, dtype=torch.int32, device=W.device)


def gptq(W, S, U, codec, block=128, M=None):
    """W [E, R, C] truth; S [E, R, C] per-weight scale; U [E, C, C] upper Cholesky factor of H^-1.
    Returns Q [E, R, C], idx [E, R, C / width], signs [E, R, C / 8]"""
    if getattr(codec, 'scalar', False):
        return gptq_scalar(W, S, U, codec, block=block, M=M)
    E, R, C = W.shape
    W = W.clone()
    Q = torch.zeros_like(W)
    idx = torch.zeros(E, R, C // codec.width, dtype=torch.long, device=W.device)
    sg = torch.zeros(E, R, C // 8, dtype=torch.int32, device=W.device)
    for i1 in range(0, C, block):
        i2 = min(i1 + block, C)
        W1 = W[:, :, i1:i2]
        Z1 = torch.zeros_like(W1)
        for g0 in range(0, i2 - i1, 8):
            g = slice(g0, g0 + 8)
            Ugg = U[:, i1 + g0:i1 + g0 + 8, i1 + g0:i1 + g0 + 8]
            Uinv = torch.linalg.inv(Ugg)                       # [E, 8, 8]
            wdiag = (Uinv * Uinv).sum(2)                       # diag(Uinv Uinv^T): error weight per column
            s = S[:, :, i1 + g0:i1 + g0 + 8]
            t = (W1[:, :, g] / s).reshape(-1, 8)
            wt = (wdiag[:, None, :] * s * s).reshape(-1, 8)
            v, gi, bits = nearest(t, wt, codec)
            q = v.view(E, R, 8) * s
            Q[:, :, i1 + g0:i1 + g0 + 8] = q
            c0 = (i1 + g0) // codec.width
            idx[:, :, c0:c0 + 8 // codec.width] = gi.view(E, R, -1)
            sg[:, :, (i1 + g0) // 8] = bits.view(E, R)
            Z = torch.bmm((W1[:, :, g] - q), Uinv)          # [E, R, 8]
            Z1[:, :, g] = Z
            if g0 + 8 < i2 - i1:
                W1[:, :, g0 + 8:] -= torch.bmm(Z, U[:, i1 + g0:i1 + g0 + 8, i1 + g0 + 8:i2])
        if i2 < C:
            W[:, :, i2:] -= torch.bmm(Z1, U[:, i1:i2, i2:])
    return Q, idx, sg


def q8_dequant(raw, rows, cols):
    b = raw.reshape(-1, 34)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    q = b[:, 2:].copy().view(np.int8).astype(np.float32)
    return (d * q).reshape(rows, cols)


def q8_dequant_batch(raw_slice, n_exp, rows, cols, dev):
    b = torch.from_numpy(np.ascontiguousarray(raw_slice).reshape(n_exp, -1, 34)).to(dev)
    d = b[:, :, :2].contiguous().view(torch.float16).float()
    q = b[:, :, 2:].contiguous().view(torch.int8).float()
    return (d * q).reshape(n_exp, rows, cols)


def read_dump(path, width, n_ids):
    """records of n_ids int16 ids + width f16 values"""
    rec = 2 * n_ids + 2 * width
    raw = np.fromfile(path, dtype=np.uint8)
    raw = raw[:len(raw) // rec * rec].reshape(-1, rec)
    ids = raw[:, :2 * n_ids].copy().view(np.int16).astype(np.int64)
    x = raw[:, 2 * n_ids:].copy().view(np.float16)
    return ids, x


def expert_H(X, ids, n_exp, prior, damp, dev, held_frac=0.1, held_mode='random'):
    """X [n, d] rows, ids [n, k] experts each row went to. Per-expert H from the first (1 - held_frac) of the rows,
    shrunk toward the all-row H with `prior` pseudo-rows. Returns H [E, d, d], held-out rows and their ids."""
    if held_mode == 'code':  # calibration order is prose 30%, code 40%, math 30%: hold out the code, a different source
        pos = np.arange(len(X)) / len(X)
        held = (pos >= 0.3) & (pos < 0.7)
    else:
        held = np.random.default_rng(0).random(len(X)) < held_frac
    Xt = torch.from_numpy(X[~held]).to(dev).float()
    it = torch.from_numpy(ids[~held]).to(dev)
    d = Xt.shape[1]
    Hall = Xt.T @ Xt / len(Xt)
    H = torch.zeros(n_exp, d, d, device=dev)
    cnt = torch.zeros(n_exp, device=dev)
    for e in range(n_exp):
        m = (it == e).any(1)
        if m.any():
            Xe = Xt[m]
            H[e] = Xe.T @ Xe
            cnt[e] = len(Xe)
    H.add_(Hall, alpha=prior)
    H.div_((cnt + prior)[:, None, None])
    diag_mean = H.diagonal(dim1=1, dim2=2).mean(1)
    idx_d = torch.arange(d, device=dev)
    H[:, idx_d, idx_d] += damp * diag_mean[:, None]
    del Xt, it, Hall
    return H, cnt, X[held], ids[held]


def upper_chol_inv(H):
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    return torch.linalg.cholesky(Hinv, upper=True)


def out_err(W, Q, X, ids, dev):
    """relative output error over held-out rows, each row scored on the experts it was routed to"""
    Xh = torch.from_numpy(X).to(dev).float()
    ih = torch.from_numpy(ids).to(dev)
    num = den = 0.0
    for e in range(W.shape[0]):
        m = (ih == e).any(1)
        if m.any():
            Y = Xh[m] @ W[e].T
            num += float(((Xh[m] @ (W[e] - Q[e]).T) ** 2).sum())
            den += float((Y ** 2).sum())
    return num / max(den, 1e-30)


def _is_hex64(val):
    return isinstance(val, str) and len(val) == 64 and all(c in '0123456789abcdefABCDEF' for c in val)


def _sha256_file_full(path, chunk_bytes=8 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _sha256_file_slice(f, offset, nbytes, chunk_bytes=8 * 1024 * 1024):
    h = hashlib.sha256()
    f.seek(int(offset))
    remaining = int(nbytes)
    while remaining > 0:
        buf = f.read(min(chunk_bytes, remaining))
        if not buf:
            raise EOFError(f'Unexpected EOF at offset {offset} ({remaining} bytes short)')
        h.update(buf)
        remaining -= len(buf)
    return h.hexdigest()


def _close_gguf_reader(rdr):
    if rdr is None:
        return
    mm = getattr(getattr(rdr, 'data', None), '_mmap', None)
    if mm is not None:
        try:
            mm.close()
        except Exception:
            pass


def file_fingerprint(path):
    """Deterministic full-file identity for GGUF/binary inputs.

    Reuses a valid `<path>.sha256` sidecar only if size + mtime_ns (+ inode
    when recorded) match; otherwise hashes the entire file (never edge-only bytes).
    """
    st = os.stat(path)
    size = int(st.st_size)
    mtime_ns = int(getattr(st, 'st_mtime_ns', int(st.st_mtime * 1e9)))
    ino = int(getattr(st, 'st_ino', 0))
    sidecar = path + '.sha256'
    full_sha256 = None
    if os.path.isfile(sidecar):
        try:
            with open(sidecar, encoding='utf-8') as sf:
                parts = sf.read().strip().split()
            if (
                len(parts) >= 3
                and _is_hex64(parts[0])
                and int(parts[1]) == size
                and int(parts[2]) == mtime_ns
                and (len(parts) < 4 or int(parts[3]) == ino)
            ):
                full_sha256 = parts[0].lower()
        except Exception:
            full_sha256 = None
    if full_sha256 is None:
        full_sha256 = _sha256_file_full(path)
    return {
        'name': os.path.basename(path),
        'bytes': size,
        'sha256': full_sha256,
    }


def hdump_fingerprint(hdump_dir, layers, calib_id=None):
    """Identity of calibration/Hessian dumps for exact recipe-based resume."""
    layer_info = {}
    for L in layers:
        for suffix in ('in', 'down'):
            p = os.path.join(hdump_dir, f'L{L}_{suffix}.bin')
            if os.path.isfile(p):
                layer_info[f'L{L}_{suffix}.bin'] = file_fingerprint(p)
            else:
                layer_info[f'L{L}_{suffix}.bin'] = None
    imat = os.path.join(hdump_dir, 'imatrix.gguf')
    info = {
        'calib_id': calib_id,
        'imatrix': file_fingerprint(imat) if os.path.isfile(imat) else None,
        'dumps': layer_info,
    }
    calib_sha_file = os.path.join(hdump_dir, 'calib.sha256')
    if not calib_id and os.path.isfile(calib_sha_file):
        with open(calib_sha_file, encoding='utf-8') as cf:
            info['calib_id'] = cf.read().strip()
    return info


def compute_recipe_key(q8_path, ud_path, hdump_dir, layers, kinds, damp, prior, held, *, calib_id=None):
    """Return (16-char recipe_key, full recipe metadata dict) covering inputs, calibration, and hyperparams."""
    meta = {
        'q8': file_fingerprint(q8_path),
        'ud': file_fingerprint(ud_path),
        'hdump': hdump_fingerprint(hdump_dir, layers, calib_id=calib_id),
        'layers': [int(x) for x in layers],
        'kinds': list(kinds),
        'damp': float(damp),
        'prior': float(prior),
        'held': str(held),
    }
    canon = json.dumps(meta, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(canon).hexdigest()[:16], meta


def _write_json_atomic(path, payload):
    tmp = f'{path}.tmp.{os.getpid()}'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write('\n')
    os.replace(tmp, path)


def verify_output_tensors(out_path, ud_path, expected_hashes):
    """Verify actual raw tensor bytes inside `out_path` against `expected_hashes` ({tname: sha256}).

    Returns `(verified, corrupted, parse_err)` where `verified` maps each validated tensor name
    to its SHA-256, `corrupted` lists tensors whose layout or raw bytes do not match, and
    `parse_err` is non-None if `out_path` or `ud_path` cannot be parsed as a GGUF.
    """
    verified = {}
    corrupted = []
    out_reader = ud_reader = None
    try:
        out_reader = gguf.GGUFReader(out_path)
        ud_reader = gguf.GGUFReader(ud_path)
        out_tensors = {
            t.name: (int(t.data_offset), int(t.n_bytes), int(t.tensor_type))
            for t in out_reader.tensors
        }
        ud_tensors = {
            t.name: (int(t.data_offset), int(t.n_bytes), int(t.tensor_type))
            for t in ud_reader.tensors
        }
    except Exception as exc:
        return {}, list(expected_hashes.keys()), f'gguf_parse_error:{exc}'
    finally:
        _close_gguf_reader(out_reader)
        _close_gguf_reader(ud_reader)

    with open(out_path, 'rb') as f:
        for tname, exp_sha in expected_hashes.items():
            if not _is_hex64(exp_sha):
                corrupted.append(tname)
                continue
            out_meta = out_tensors.get(tname)
            ud_meta = ud_tensors.get(tname)
            if out_meta is None or ud_meta is None or out_meta != ud_meta:
                corrupted.append(tname)
                continue
            off, nbytes, _ = out_meta
            try:
                actual_sha = _sha256_file_slice(f, off, nbytes)
            except Exception:
                corrupted.append(tname)
                continue
            if actual_sha == exp_sha.lower():
                verified[tname] = actual_sha
            else:
                corrupted.append(tname)
    return verified, corrupted, None


def prepare_resume_state(out_path, ud_path, manifest_path, recipe_key, *, resume, dry, recipe_meta=None):
    """Decide whether to copy a fresh base GGUF and which tensors can safely be resumed.

    Invariants (#18):
    - NEVER skip tensors from `<out>.log` when `--out` does not already exist on disk
      or does not match the current `recipe_key` (and `--ud` byte size).
    - NEVER skip a tensor unless its actual raw bytes inside `--out` match the SHA-256
      recorded in `<out>.gptq.json` (`completed_tensors[tname]`).
    """
    log_path = out_path + '.log'
    out_existed = os.path.isfile(out_path)
    ud_bytes = os.path.getsize(ud_path)
    can_resume = False
    reason = 'fresh'
    verified_tensors = {}
    corrupted_tensors = []

    if resume:
        if not out_existed:
            reason = 'out_missing'
        elif os.path.getsize(out_path) != ud_bytes:
            reason = 'out_size_mismatch'
        elif not os.path.isfile(manifest_path):
            reason = 'manifest_missing'
        else:
            try:
                with open(manifest_path, encoding='utf-8') as mf:
                    prev = json.load(mf)
            except Exception:
                prev = None
            if not (isinstance(prev, dict) and prev.get('recipe_key') == recipe_key):
                reason = 'recipe_mismatch'
            elif not isinstance(prev.get('completed_tensors'), dict):
                reason = 'manifest_missing_tensor_hashes'
            else:
                verified, corrupted, parse_err = verify_output_tensors(
                    out_path, ud_path, prev['completed_tensors']
                )
                if parse_err is not None:
                    reason = 'out_unreadable'
                    corrupted_tensors = corrupted
                elif corrupted:
                    reason = 'tensor_sha256_mismatch'
                    corrupted_tensors = corrupted
                    verified_tensors = verified
                else:
                    can_resume = True
                    reason = 'recipe_match'
                    verified_tensors = verified

    done_tensors = set(verified_tensors.keys()) if can_resume else set()

    need_fresh_copy = (not dry) and (not can_resume)
    if need_fresh_copy:
        if out_existed and resume and reason != 'fresh':
            extra = f' corrupted={corrupted_tensors[:5]}' if corrupted_tensors else ''
            print(
                f'[gptq] existing output cannot be resumed ({reason}{extra}); '
                f're-copying clean base GGUF for recipe_key={recipe_key}',
                flush=True,
            )
        elif not out_existed and resume and os.path.isfile(log_path):
            print(
                f'[gptq] --out missing while stale log exists ({log_path}); '
                f'ignoring stale log and copying clean base GGUF for recipe_key={recipe_key}',
                flush=True,
            )
        out_dir = os.path.dirname(os.path.abspath(out_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        shutil.copyfile(ud_path, out_path)
        # Reset stale log on fresh base copy so a subsequent crash-resume only reflects writes to this file
        with open(log_path, 'w', encoding='utf-8'):
            pass
        # Write in-progress manifest with exact recipe_key immediately so mid-run resumes verify recipe_key
        _write_json_atomic(manifest_path, {
            'schema_version': 2,
            'recipe_key': recipe_key,
            'complete': False,
            'status': 'running',
            'out_path': os.path.abspath(out_path),
            'out_bytes': int(ud_bytes),
            'recipe': recipe_meta,
            'completed_tensors': {},
            'started_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        })

    return {
        'can_resume': can_resume,
        'need_fresh_copy': need_fresh_copy,
        'reason': reason,
        'done_tensors': done_tensors,
        'verified_tensors': verified_tensors if can_resume else {},
        'corrupted_tensors': corrupted_tensors,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--q8', required=True)
    ap.add_argument('--ud', required=True)
    ap.add_argument('--hdump', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--layers', default='0-39')
    ap.add_argument('--kinds', default='gate,up,down')
    ap.add_argument('--device', default='cuda' if (torch is not None and torch.cuda.is_available()) else 'cpu')
    ap.add_argument('--prior', type=float, default=256)
    ap.add_argument('--damp', type=float, default=0.01)
    ap.add_argument('--chunk', type=int, default=32, help='experts per GPU batch')
    ap.add_argument('--check', action='store_true', help='verify packed bytes decode to the rounded weights')
    ap.add_argument('--held', default='random', choices=['random', 'code'], help='held-out rows: random 10%, or the code part')
    ap.add_argument('--dry', action='store_true', help='report errors only, write nothing')
    ap.add_argument('--resume', action='store_true', help='skip tensors already recorded in <out>.log for this exact recipe key')
    ap.add_argument('--no-eval-unsloth', action='store_true', help='skip CPU dequant of Unsloth baseline for faster runs')
    ap.add_argument('--calib-id', default=None, help='Calibration corpus SHA-256 or ID to include in resume recipe key')
    ap.add_argument('--manifest', default=None, help='Output JSON manifest path (default: <out>.gptq.json)')
    ap.add_argument('--allow-missing-dumps', action='store_true', help='Allow skipping layers without L{L}_in/down.bin (not for production)')
    a = ap.parse_args(argv)
    dev = a.device
    lo, hi = (int(x) for x in a.layers.split('-'))
    layers = list(range(lo, hi + 1))
    kinds = [k.strip() for k in a.kinds.split(',') if k.strip()]
    manifest_path = a.manifest or (a.out + '.gptq.json')

    # Fail fast if any required Hessian dumps are missing or empty (item #17)
    missing_dumps = []
    for L in layers:
        for suffix in ('in', 'down'):
            dp = os.path.join(a.hdump, f'L{L}_{suffix}.bin')
            if not os.path.isfile(dp) or os.path.getsize(dp) == 0:
                missing_dumps.append(dp)
    if missing_dumps and not a.allow_missing_dumps:
        raise FileNotFoundError(
            f'Missing or empty Hessian dump(s) ({len(missing_dumps)} total, first 5: {missing_dumps[:5]}). '
            'Refusing to silently skip layers; pass --allow-missing-dumps only for partial debug runs.'
        )

    recipe_key, recipe_meta = compute_recipe_key(
        a.q8, a.ud, a.hdump, layers, kinds, a.damp, a.prior, a.held, calib_id=a.calib_id
    )
    print(f'[gptq] recipe_key={recipe_key} layers={a.layers} kinds={",".join(kinds)} damp={a.damp} prior={a.prior} held={a.held}', flush=True)

    # Guard against resuming when --out is missing, mismatched, or tensor bytes are damaged (item #18)
    resume_state = prepare_resume_state(
        a.out, a.ud, manifest_path, recipe_key,
        resume=a.resume, dry=a.dry, recipe_meta=recipe_meta,
    )
    done_tensors = set(resume_state['done_tensors'])
    completed_tensors = dict(resume_state.get('verified_tensors') or {})
    ud_bytes = os.path.getsize(a.ud)
    recipe_tag = f'recipe={recipe_key}'

    q8_reader = gguf.GGUFReader(a.q8)
    ud_reader = gguf.GGUFReader(a.ud)
    q8 = {t.name: t for t in q8_reader.tensors}
    ud = {t.name: t for t in ud_reader.tensors}
    out = None if a.dry else np.memmap(a.out, dtype=np.uint8, mode='r+')
    log = None if a.dry else open(a.out + '.log', 'a', encoding='utf-8')

    expected_quant_tensors = []
    quantized_tensors = []
    resumed_tensors = []
    kept_tensors = []
    skipped_missing_dump_tensors = []
    check_passed_count = 0

    try:
        for L in layers:
            din = os.path.join(a.hdump, f'L{L}_in.bin')
            ddn = os.path.join(a.hdump, f'L{L}_down.bin')
            if not os.path.isfile(din) or not os.path.isfile(ddn):
                print(f'layer {L}: no dump, skipped (--allow-missing-dumps)', flush=True)
                for kind in kinds:
                    skipped_missing_dump_tensors.append(f'blk.{L}.ffn_{kind}_exps.weight')
                continue
            t0 = time.time()
            n_used = 8
            ids_in, X_in = read_dump(din, 2048, n_used)
            ids_dn, X_dn = read_dump(ddn, 512, 1)
            cached_in_H = None
            for kind in kinds:
                name = f'blk.{L}.ffn_{kind}_exps.weight'
                if name not in ud:
                    raise KeyError(f'Expected tensor {name!r} not found in --ud {a.ud}')
                if name not in q8:
                    raise KeyError(f'Expected tensor {name!r} not found in --q8 {a.q8}')
                tu = ud[name]
                codec = CODECS.get(T(tu.tensor_type))
                if codec is None:
                    print(f'{name}: {T(tu.tensor_type).name} kept', flush=True)
                    kept_tensors.append(name)
                    continue
                expected_quant_tensors.append(name)
                if name in done_tensors:
                    exp_sha = completed_tensors.get(name)
                    actual_sha = None
                    if out is not None and _is_hex64(exp_sha):
                        off = int(tu.data_offset)
                        nbytes = int(tu.n_bytes)
                        actual_sha = hashlib.sha256(memoryview(out[off:off + nbytes])).hexdigest()
                    elif a.dry and _is_hex64(exp_sha):
                        actual_sha = exp_sha.lower()
                    if actual_sha is not None and actual_sha == exp_sha.lower():
                        print(f'{name}: already done ({recipe_tag}, sha256={actual_sha[:12]}), skipped', flush=True)
                        resumed_tensors.append(name)
                        continue
                    print(
                        f'{name}: recorded sha256 mismatch in --out ({actual_sha} != {exp_sha}); re-quantizing',
                        flush=True,
                    )
                    done_tensors.discard(name)
                    completed_tensors.pop(name, None)
                n_exp = int(tu.shape[2]) if len(tu.shape) >= 3 else 256
                if kind == 'down':
                    if cached_in_H is not None:
                        del cached_in_H
                        cached_in_H = None
                        if torch is not None and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    H, cnt, Xh, ih = expert_H(X_dn, ids_dn, n_exp, a.prior, a.damp, dev, held_mode=a.held)
                else:
                    if cached_in_H is None or cached_in_H[0].shape[0] != n_exp:
                        if cached_in_H is not None:
                            del cached_in_H
                            cached_in_H = None
                            if torch is not None and torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        cached_in_H = expert_H(X_in, ids_in, n_exp, a.prior, a.damp, dev, held_mode=a.held)
                    H, cnt, Xh, ih = cached_in_H
                rows, cols = int(tu.shape[1]), int(tu.shape[0])
                blocks_all = np.asarray(tu.data).reshape(n_exp, rows * cols // QK, codec.block_bytes)
                q8_all = np.asarray(q8[name].data)
                new_all = np.empty_like(blocks_all)
                e_ud = e_new = 0.0
                for e0 in range(0, n_exp, a.chunk):
                    es = range(e0, min(e0 + a.chunk, n_exp))
                    W = q8_dequant_batch(q8_all[e0:e0 + len(es)], len(es), rows, cols, dev)
                    blocks = blocks_all[e0:e0 + len(es)].reshape(-1, codec.block_bytes)
                    S = torch.from_numpy(codec.scales(blocks)).to(dev)
                    S = S.view(len(es), rows, cols // codec.sub).repeat_interleave(codec.sub, 2)
                    M = None
                    if hasattr(codec, 'mins'):
                        M = torch.from_numpy(codec.mins(blocks)).to(dev)
                        M = M.view(len(es), rows, cols // codec.sub).repeat_interleave(codec.sub, 2)
                    U = upper_chol_inv(H[e0:e0 + len(es)])
                    Q, gidx, sg = gptq(W, S, U, codec, M=M)
                    newb = codec.pack(blocks, gidx.cpu().numpy().reshape(len(blocks), -1),
                                      sg.cpu().numpy().astype(np.uint8).reshape(len(blocks), -1))
                    if a.check and e0 == 0:
                        dq = dequantize(newb[:rows * cols // QK], codec.qtype).reshape(rows, cols)
                        err = np.abs(dq - Q[0].cpu().numpy()).max() / np.abs(dq).max()
                        assert err < 1e-3, f'{name}: packed bytes decode differently (rel {err:.2e})'
                        check_passed_count += 1
                    new_all[e0:e0 + len(es)] = newb.reshape(len(es), -1, codec.block_bytes)
                    ih_local = ih - e0
                    if not a.no_eval_unsloth:
                        A = torch.from_numpy(dequantize(blocks, codec.qtype).reshape(len(es), rows, cols)).to(dev)
                        e_ud += out_err(W, A, Xh, ih_local, dev) * len(es)
                        del A
                    e_new += out_err(W, Q, Xh, ih_local, dev) * len(es)
                    del W, S, M, U, Q
                raw_flat = np.ascontiguousarray(new_all).reshape(-1)
                tensor_sha256 = hashlib.sha256(memoryview(raw_flat)).hexdigest()
                if out is not None:
                    off = int(tu.data_offset)
                    out[off:off + raw_flat.nbytes] = raw_flat
                    out.flush()
                    completed_tensors[name] = tensor_sha256
                    _write_json_atomic(manifest_path, {
                        'schema_version': 2,
                        'recipe_key': recipe_key,
                        'complete': False,
                        'status': 'running',
                        'out_path': os.path.abspath(a.out),
                        'out_bytes': int(ud_bytes),
                        'recipe': recipe_meta,
                        'completed_tensors': completed_tensors,
                        'updated_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    })
                quantized_tensors.append(name)
                msg = (f'{name} {codec.qtype.name} {recipe_tag} sha256={tensor_sha256[:12]} damp {a.damp} prior {a.prior} held {a.held}: '
                       f'held-out output error unsloth {e_ud / n_exp:.4f} -> ours {e_new / n_exp:.4f}'
                       f' (x{e_ud / max(e_new, 1e-12):.2f}), rows/expert min {int(cnt.min())} median {int(cnt.median())}')
                print(msg, flush=True)
                if log is not None:
                    log.write(msg + '\n'); log.flush()
                if kind == 'down':
                    del H
                    if torch is not None and torch.cuda.is_available():
                        torch.cuda.empty_cache()
            if cached_in_H is not None:
                del cached_in_H
                cached_in_H = None
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            print(f'layer {L} done in {time.time() - t0:.0f} s', flush=True)
    finally:
        if log is not None:
            log.close()
        if out is not None:
            out.flush()
            mm = getattr(out, '_mmap', None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
            del out
        for rdr in (q8_reader, ud_reader):
            mm = getattr(getattr(rdr, 'data', None), '_mmap', None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
        del q8, ud, q8_reader, ud_reader
        gc.collect()

    covered = set(quantized_tensors) | set(resumed_tensors)
    missing_tensors = [t for t in expected_quant_tensors if t not in covered]
    complete = (
        len(missing_tensors) == 0
        and len(skipped_missing_dump_tensors) == 0
        and len(expected_quant_tensors) > 0
    )
    manifest = {
        'schema_version': 2,
        'recipe_key': recipe_key,
        'complete': complete,
        'status': 'complete' if complete else 'incomplete',
        'out_path': os.path.abspath(a.out),
        'out_bytes': int(os.path.getsize(a.out)) if os.path.exists(a.out) else None,
        'recipe': recipe_meta,
        'completed_tensors': completed_tensors,
        'expected_quant_count': len(expected_quant_tensors),
        'quantized_count': len(quantized_tensors),
        'resumed_count': len(resumed_tensors),
        'kept_count': len(kept_tensors),
        'skipped_missing_dump_tensors': skipped_missing_dump_tensors,
        'missing_tensors': missing_tensors,
        'check_enabled': bool(a.check),
        'check_passed_count': check_passed_count,
        'finished_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    if not a.dry:
        _write_json_atomic(manifest_path, manifest)
    if not complete:
        raise RuntimeError(
            f'GPTQ coverage check failed: expected={len(expected_quant_tensors)} '
            f'covered={len(covered)} missing={len(missing_tensors)} '
            f'skipped_dumps={len(skipped_missing_dump_tensors)}'
        )
    print(f'[gptq] COMPLETE recipe_key={recipe_key} covered={len(covered)}/{len(expected_quant_tensors)} kept={len(kept_tensors)} manifest={manifest_path}', flush=True)
    return manifest


if __name__ == '__main__':
    main()
