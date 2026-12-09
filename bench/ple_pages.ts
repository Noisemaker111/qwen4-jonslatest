// How many PLE table pages a prompt reads from the 21.8 GB per-layer-embedding table (Qwen4's n-gram engram), by the
// engine's own hash (Qwen4::ple_rows in research/external/PolyStrata/engine/src/poly/qwen4.cpp): the random 4 KiB
// reads a cold first prompt makes before its PLE layer, which bench/cold_read_sim.cpp replays.
//   bun bench/ple_pages.ts <prompt.ids (comma-separated token ids)> [--model <gguf shard 1>] [--rows <out.bin> [--remap <seed>]]
import { openSync, readSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const ROOT = resolve(import.meta.dir, "..");
const ids = readFileSync(process.argv[2], "utf-8").trim().split(",").map(Number);
const mi = process.argv.indexOf("--model");
const MODEL = resolve(ROOT, mi > 0 ? process.argv[mi + 1] : "models/qwen4-obliterated/UD-IQ4_XS-Q8PLE/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf");

// one GGUF file's header: metadata, tensor offsets (from the data start) and where its data starts
function header(path: string) {
  const fd = openSync(path, "r");
  const head = Buffer.alloc(64 << 20);
  readSync(fd, head, 0, head.length, 0);
  let o = 4;
  const u32 = () => { const v = head.readUInt32LE(o); o += 4; return v; };
  const u64 = () => { const v = head.readBigUInt64LE(o); o += 8; return v; };
  const str = () => { const n = Number(u64()); const s = head.toString("utf-8", o, o + n); o += n; return s; };
  const W: Record<number, number> = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
  const val = (t: number): any => {
    if (t === 8) return str();
    if (t === 9) { const et = u32(), n = Number(u64()); const a: any[] = []; for (let i = 0; i < n; i++) a.push(val(et)); return a; }
    const w = W[t];
    const v = w === 8 ? head.readBigUInt64LE(o) : w === 4 ? BigInt(head.readUInt32LE(o)) : w === 2 ? BigInt(head.readUInt16LE(o)) : BigInt(head[o]);
    o += w; return v;
  };
  u32();
  const nt = Number(u64()), nkv = Number(u64());
  const kv: Record<string, any> = {};
  for (let i = 0; i < nkv; i++) { const k = str(); kv[k] = val(u32()); }
  const tensors: Record<string, bigint> = {};
  for (let i = 0; i < nt; i++) { const name = str(); const nd = u32(); for (let d = 0; d < nd; d++) u64(); u32(); tensors[name] = u64(); }
  const align = BigInt(kv["general.alignment"] ?? 32n);
  const dataStart = ((BigInt(o) + align - 1n) / align) * align;
  return { kv, tensors, dataStart };
}
const { kv } = header(MODEL);
const a = "qwen4exp";
const ngram = Number(kv[`${a}.ple.ngram_size`]), perGram = Number(kv[`${a}.ple.heads_per_ngram`]);
const eos = BigInt(kv[`${a}.ple.eos_token_id`]);
const mult: bigint[] = kv[`${a}.ple.layer_multipliers`], offs: bigint[] = kv[`${a}.ple.head_offsets`], vocab: bigint[] = kv[`${a}.ple.head_vocab_sizes`];
const headDim = Number(kv[`${a}.embedding_length_per_layer_input`]);
const rowBytes = BigInt(headDim / 32 * 34);   // Q8_0 rows
const M = (1n << 64n) - 1n;
// --rows <out.bin>: every row's byte offset in the PLE table's file (u64, token-major, the heads in order), for
// bench/ple_cold_fetch.cpp; --remap <seed>: each distinct token id becomes another (same repeats, fresh rows: the shard
// cannot be dropped while a model maps it)
const ri = process.argv.indexOf("--rows"), si = process.argv.indexOf("--remap");
let tableAt = 0n, tableFile = "";
if (ri > 0) {
  const n = Number(kv["split.count"] ?? 1n);
  for (let i = 1; i <= n && !tableFile; i++) {
    const f = MODEL.replace(/-\d{5}-of-/, `-${String(i).padStart(5, "0")}-of-`);
    const h = header(f);
    const t = h.tensors["per_layer_token_embd.weight"];
    if (t !== undefined) tableAt = h.dataStart + t, tableFile = f;
  }
  if (!tableFile) throw new Error("no per_layer_token_embd.weight in the model's shards");
}
if (si > 0) {
  let x = BigInt(process.argv[si + 1]) * 0x9E3779B97F4A7C15n & M || 1n;
  const to = new Map<number, number>();
  for (let i = 0; i < ids.length; i++) {
    if (BigInt(ids[i]) === BigInt(kv["qwen4exp.ple.eos_token_id"])) continue;
    if (!to.has(ids[i])) { x ^= (x << 13n) & M; x ^= x >> 7n; x ^= (x << 17n) & M; to.set(ids[i], Number(x % 150000n)); }
    ids[i] = to.get(ids[i])!;
  }
}
const out: bigint[] = [];
const pages = new Set<bigint>();
let rows = 0;
for (let p = 0; p < ids.length; p++) {
  const ctx: bigint[] = [BigInt(ids[p])];
  let cut = false;
  for (let s = 1; s < ngram; s++) {
    const pt = p - s >= 0 ? BigInt(ids[p - s]) : -1n;
    cut = cut || pt < 0n || pt === eos;
    ctx.push(cut ? eos : pt);
  }
  for (let ng = 2; ng <= ngram; ng++) {
    let mixed = (ctx[0] * mult[0]) & M;
    for (let j = 1; j < ng; j++) mixed ^= (ctx[j] * mult[j]) & M;
    for (let g = 0; g < perGram; g++) {
      const h = (ng - 2) * perGram + g;
      const row = (mixed % vocab[h]) + offs[h];
      const at = row * rowBytes;
      pages.add(at / 4096n); pages.add((at + rowBytes - 1n) / 4096n);
      if (ri > 0) out.push(tableAt + at);
      rows++;
    }
  }
}
console.log(`ple_pages: ${ids.length} tokens, ${rows} rows, ${pages.size} distinct 4 KiB pages (${(pages.size * 4096 / 2 ** 20).toFixed(0)} MiB of random reads)`);
if (ri > 0) {
  const b = Buffer.alloc(out.length * 8);
  out.forEach((v, i) => b.writeBigUInt64LE(v, i * 8));
  writeFileSync(process.argv[ri + 1], b);
  console.log(`ple_pages: ${out.length} row offsets in ${tableFile} (table at ${tableAt}) -> ${process.argv[ri + 1]}`);
}
