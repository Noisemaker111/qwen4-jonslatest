"""Assemble GGUFs whose routed-expert tensors come from different quantization levels, without re-quantizing.

  bank SRC OUT                    keep only the routed-expert tensors of SRC (one level's "database")
  ple-shard SRC PREFIX            write PREFIX-00002-of-00002.gguf holding only the PLE tensor of SRC
  stitch BASE OUT_SHARD1 GENOME --bank LEVEL=PATH ...
                                  write shard 1 of 2: every BASE tensor except the PLE tensor, with each expert
                                  tensor taken from the bank of the level GENOME assigns (BASE's own level otherwise)
  package SHARD1 SHARD2           write SHARD1.package.json (shard 1 sha256 + the PLE tensor's identity) so
                                  relay_to_vps.py can check the copy and tools/strip_ple_shard.py --src-manifest
                                  can splice the blk.40.* MTP layer in on the VPS

The split pair loads in llama.cpp and PolyStrata like colab strip_ple_shard output; writing only shard 1 per
candidate keeps the 20 GB PLE tensor out of every EvoPress evaluation. GENOME is JSON {tensor_name: level_name}.
The pinned OBLITERATED Q8_0 has no blk.40.* MTP layer, so a stitched shard 1 has none either: latest's drafts
need it spliced in on the VPS before the model runs on PolyStrata.
"""
import argparse, hashlib, json, os, re, sys, time

here = os.path.dirname(os.path.abspath(__file__))
for p in ('/content/llama.cpp/gguf-py', os.path.join(here, '..', 'src', 'llama.cpp-59b716523', 'gguf-py')):
    if os.path.isdir(p):
        sys.path.insert(0, p)
import gguf  # noqa: E402

EXPERT_RE = re.compile(r'^blk\.\d+\.ffn_(gate|up|down)_exps\.weight$')
PLE_TENSOR = 'per_layer_token_embd.weight'
SKIP_KEYS = {gguf.Keys.General.ARCHITECTURE, 'split.no', 'split.count', 'split.tensors.count'}


def is_expert(name):
    return bool(EXPERT_RE.match(name))


def _arch(reader):
    f = reader.fields.get(gguf.Keys.General.ARCHITECTURE)
    return f.contents() if f is not None else 'qwen4'


def _copy_kv(reader, w):
    for field in reader.fields.values():
        if field.name in SKIP_KEYS or field.name.startswith('GGUF.'):
            continue
        vt = field.types[0]
        w.add_key_value(field.name, field.contents(), vt,
                        sub_type=field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)


def _write(path, reader, tensors, split_no=None, copy_kv=True, *, split_count=2, total_tensors=None):
    tmp = f'{path}.tmp.{os.getpid()}'
    w = gguf.GGUFWriter(tmp, arch=_arch(reader), endianess=reader.endianess)
    try:
        if copy_kv:
            _copy_kv(reader, w)
        if split_no is not None:
            w.add_key_value('split.no', split_no, gguf.GGUFValueType.UINT16)
            w.add_key_value('split.count', split_count, gguf.GGUFValueType.UINT16)
            if split_no == 0:
                # The ordinary split pair has exactly one PLE tensor in its second file.
                if total_tensors is None and split_count != 2:
                    raise ValueError('a multi-file tensor bank needs the total model tensor count')
                count = len(tensors) + 1 if total_tensors is None else total_tensors
                w.add_key_value('split.tensors.count', count, gguf.GGUFValueType.INT32)
        for t in tensors:
            w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_ti_data_to_file()
        for t in tensors:
            w.write_tensor_data(t.data, tensor_endianess=reader.endianess)
        w.close()
    except BaseException:
        w.close()
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    os.replace(tmp, path)


def level_name(t):
    return gguf.GGMLQuantizationType(int(t.tensor_type)).name


def bank(src, out):
    r = gguf.GGUFReader(src)
    _write(out, r, [t for t in r.tensors if is_expert(t.name)], copy_kv=False)


def ple_shard(src, prefix):
    r = gguf.GGUFReader(src)
    ple = [t for t in r.tensors if t.name == PLE_TENSOR]
    if len(ple) != 1:
        raise RuntimeError(f'{src}: expected one {PLE_TENSOR}, found {len(ple)}')
    out = f'{prefix}-00002-of-00002.gguf'
    _write(out, r, ple, split_no=1, copy_kv=False)
    return out


def strip_core(src, out_shard1):
    """Write shard 1 of 2 (every tensor of SRC except per_layer_token_embd.weight) with split.tensors.count set."""
    if not out_shard1.endswith('-00001-of-00002.gguf'):
        raise ValueError('stripped core output must be shard 1 of 2 (…-00001-of-00002.gguf)')
    r = gguf.GGUFReader(src)
    core = [t for t in r.tensors if t.name != PLE_TENSOR]
    if len(core) == len(r.tensors):
        raise RuntimeError(f'{src}: missing {PLE_TENSOR}')
    _write(out_shard1, r, core, split_no=0)
    return out_shard1


def _sha256(view, chunk=8 << 20):
    h = hashlib.sha256()
    for off in range(0, len(view), chunk):
        h.update(view[off:off + chunk])
    return h.hexdigest()


def package(shard1, shard2):
    """Write shard1.package.json in tools/strip_ple_shard.py's schema (no MTP splice yet)."""
    r1, r2 = gguf.GGUFReader(shard1), gguf.GGUFReader(shard2)
    ple = [t for t in r2.tensors if t.name == PLE_TENSOR]
    if len(ple) != 1 or any(t.name == PLE_TENSOR for t in r1.tensors):
        raise RuntimeError(f'{shard2} must hold the one {PLE_TENSOR} and {shard1} none')
    p = ple[0]
    with open(shard1, 'rb') as f:
        sha1 = hashlib.sha256()
        for blk in iter(lambda: f.read(8 << 20), b''):
            sha1.update(blk)
    out = {
        'schema_version': 2, 'shard1_transfer_ready': True, 'package_ready': False,
        'created_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'architecture': _arch(r1),
        'shard1': {'path': os.path.abspath(shard1), 'filename': os.path.basename(shard1),
                   'bytes': os.path.getsize(shard1), 'sha256': sha1.hexdigest(), 'tensor_count': len(r1.tensors),
                   'split_no': 0, 'split_count': 2},
        'donor': {'splice_prefix': 'blk.40.', 'splice_status': 'none', 'spliced_count': 0,
                  'present_prefix_count': sum(t.name.startswith('blk.40.') for t in r1.tensors)},
        'ple': {'tensor_name': PLE_TENSOR, 'type_id': int(p.tensor_type), 'type': level_name(p),
                'shape': [int(x) for x in p.data.shape], 'nbytes': int(p.data.nbytes),
                'tensor_sha256': _sha256(memoryview(p.data).cast('B'))},
    }
    path = f'{shard1}.package.json'
    with open(path + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    os.replace(path + '.tmp', path)
    return path


class Banks:
    """Expert tensors by level; the base file supplies its own level and every non-expert tensor."""

    def __init__(self, base, banks):
        self.base = gguf.GGUFReader(base)
        self.by_level = {}
        for t in self.base.tensors:
            if is_expert(t.name):
                self.by_level.setdefault(level_name(t), {})[t.name] = t
        for level, path in banks.items():
            r = gguf.GGUFReader(path)
            got = {t.name: t for t in r.tensors if is_expert(t.name)}
            bad = {level_name(t) for t in got.values()} - {level}
            if bad:
                raise ValueError(f'bank {path} labelled {level} holds {sorted(bad)}')
            self.by_level[level] = got
        self.experts = sorted(n for n in (t.name for t in self.base.tensors) if is_expert(n))
        for level, ts in self.by_level.items():
            missing = set(self.experts) - set(ts)
            if missing:
                raise ValueError(f'level {level} lacks {len(missing)} expert tensors, e.g. {sorted(missing)[:2]}')
        self.fixed_bytes = sum(int(t.data.nbytes) for t in self.base.tensors
                               if not is_expert(t.name) and t.name != PLE_TENSOR)

    def tensor_bytes(self, name, level):
        return int(self.by_level[level][name].data.nbytes)

    def core_bytes(self, genome):
        return self.fixed_bytes + sum(self.tensor_bytes(n, genome[n]) for n in self.experts)

    def stitch(self, genome, out_shard1):
        if not out_shard1.endswith('-00001-of-00002.gguf'):
            raise ValueError('stitched output must be shard 1 of 2 (…-00001-of-00002.gguf)')
        tensors = []
        for t in self.base.tensors:
            if t.name == PLE_TENSOR:
                continue
            tensors.append(self.by_level[genome[t.name]][t.name] if is_expert(t.name) else t)
        _write(out_shard1, self.base, tensors, split_no=0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('bank')
    b.add_argument('src')
    b.add_argument('out')
    p = sub.add_parser('ple-shard')
    p.add_argument('src')
    p.add_argument('prefix')
    s = sub.add_parser('stitch')
    s.add_argument('base')
    s.add_argument('out')
    s.add_argument('genome')
    s.add_argument('--bank', action='append', default=[])
    k = sub.add_parser('package')
    k.add_argument('shard1')
    k.add_argument('shard2')
    sc = sub.add_parser('strip-core')
    sc.add_argument('src')
    sc.add_argument('out')
    a = ap.parse_args(argv)
    if a.cmd == 'bank':
        bank(a.src, a.out)
    elif a.cmd == 'ple-shard':
        print(ple_shard(a.src, a.prefix))
    elif a.cmd == 'strip-core':
        print(strip_core(a.src, a.out))
    elif a.cmd == 'package':
        print(package(a.shard1, a.shard2))
    else:
        banks = Banks(a.base, dict(x.split('=', 1) for x in a.bank))
        genome = json.load(open(a.genome, encoding='utf-8'))
        banks.stitch(genome, a.out)
        print(json.dumps({'out': a.out, 'core_bytes': banks.core_bytes(genome)}))


if __name__ == '__main__':
    main()
