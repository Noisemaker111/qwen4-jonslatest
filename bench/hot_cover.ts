// How much of the RAM-side expert traffic a small pinned copy of the hottest experts would cover, from the real
// expert-use profile (no GPU): which experts the card holds, which the copy would hold, and what share of a turn's
// RAM-side expert bytes falls in the copy, for decode (use-weighted) and for prompt reads of N tokens (every expert a
// read touches at least once is staged whole).
//   bun bench/hot_cover.ts [--model <gguf shard 1>] [--profile <eprof>] [--vram-experts 2008] [--gib 1,2,3] [--reads 80,2803,15075]
// The card's set is emulated as the engine fills it (fill_expert_cache: by use per byte, the profile's counts) up to the
// number of experts the engine's log says it holds ("N of M routed experts in VRAM").  The copy takes the RAM-side
// experts by use per byte too.  P(expert touched by an N-token read) = 1 - (1 - p)^(N * k), p its share of its layer's
// picks.  Checked against the engine's own "experts copied X MiB ahead" for a read of 2,803 tokens.
import { openSync, readSync, fstatSync, readFileSync, readdirSync } from "node:fs";
import { dirname, join, resolve } from "node:path";

const ROOT = resolve(import.meta.dir, "..");
const arg = (n: string, d: string) => { const i = process.argv.indexOf(`--${n}`); return i > 0 ? process.argv[i + 1] : d; };
const MODEL = resolve(ROOT, arg("model", "models/qwen4-obliterated/UD-IQ4_XS-Q8PLE/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf"));
const PROFILE = resolve(ROOT, arg("profile", "tools/qwen4-gateway/obl-iq4.eprof"));
const VRAM_N = Number(arg("vram-experts", "2008"));
const GIBS = arg("gib", "1,2,3").split(",").map(Number);
const READS = arg("reads", "80,2803,15075").split(",").map(Number);

// --- GGUF: tensor sizes by offset differences (type-agnostic), and the expert count / experts a token
function readGguf(path: string) {
  const fd = openSync(path, "r");
  const size = fstatSync(fd).size;
  const head = Buffer.alloc(Math.min(size, 64 << 20));
  readSync(fd, head, 0, head.length, 0);
  let o = 0;
  const u32 = () => { const v = head.readUInt32LE(o); o += 4; return v; };
  const u64 = () => { const v = Number(head.readBigUInt64LE(o)); o += 8; return v; };
  const str = () => { const n = u64(); const s = head.toString("utf-8", o, o + n); o += n; return s; };
  const W: Record<number, number> = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
  const val = (t: number): any => {
    if (t === 8) return str();
    if (t === 9) { const et = u32(), n = u64(); const a = []; for (let i = 0; i < n; i++) a.push(val(et)); return a; }
    const w = W[t]; const v = w === 4 ? head.readUInt32LE(o) : w === 8 ? Number(head.readBigUInt64LE(o)) : w === 2 ? head.readUInt16LE(o) : head[o];
    o += w; return v;
  };
  if (head.toString("ascii", 0, 4) !== "GGUF") throw new Error(`${path}: not GGUF`);
  o = 4; u32();
  const nt = u64(), nkv = u64();
  const kv: Record<string, any> = {};
  for (let i = 0; i < nkv; i++) { const k = str(); const t = u32(); kv[k] = val(t); }
  const ts: { name: string; off: number }[] = [];
  for (let i = 0; i < nt; i++) { const name = str(); const nd = u32(); for (let d = 0; d < nd; d++) u64(); u32(); ts.push({ name, off: u64() }); }
  const align = kv["general.alignment"] ?? 32;
  const dataStart = Math.ceil(o / align) * align;
  const sorted = [...ts].sort((a, b) => a.off - b.off);
  const bytes: Record<string, number> = {}, offs: Record<string, number> = {};
  sorted.forEach((t, i) => { bytes[t.name] = (i + 1 < sorted.length ? sorted[i + 1].off : size - dataStart) - t.off; offs[t.name] = t.off; });
  return { kv, bytes, offs, dataStart };
}

const shards = readdirSync(dirname(MODEL)).filter((f) => f.endsWith(".gguf")).map((f) => join(dirname(MODEL), f));
const kv: Record<string, any> = {};
const bytes: Record<string, number> = {};
for (const s of shards) { const g = readGguf(s); Object.assign(kv, g.kv); Object.assign(bytes, g.bytes); }
const arch = kv["general.architecture"];
const NE = kv[`${arch}.expert_count`], K = kv[`${arch}.expert_used_count`];
const layerBytes = new Map<number, number>();
for (const [name, b] of Object.entries(bytes)) {
  const m = name.match(/^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps\./);
  if (m) layerBytes.set(+m[1], (layerBytes.get(+m[1]) ?? 0) + b);
}

// --- profile counts
const counts = new Map<string, number>();
for (const line of readFileSync(PROFILE, "utf-8").split(/\r?\n/)) {
  const [l, e, n] = line.trim().split(/\s+/).map(Number);
  if (Number.isFinite(n) && n > 0) counts.set(`${l} ${e}`, n);
}
type X = { l: number; e: number; b: number; c: number; p: number };
const all: X[] = [];
for (const [l, lb] of layerBytes) {
  let tot = 0;
  for (let e = 0; e < NE; e++) tot += counts.get(`${l} ${e}`) ?? 0;
  for (let e = 0; e < NE; e++) {
    const c = counts.get(`${l} ${e}`) ?? 0;
    all.push({ l, e, b: lb / NE, c, p: tot ? c / tot : 1 / NE });
  }
}
const byValue = (a: X, b: X) => b.c / b.b - a.c / a.b;
all.sort(byValue);
const vram = all.slice(0, VRAM_N), ram = all.slice(VRAM_N);
const GiB = 2 ** 30, MiB = 2 ** 20;
const sum = (xs: X[], f: (x: X) => number) => xs.reduce((s, x) => s + f(x), 0);
const ramBytes = sum(ram, (x) => x.b), ramUses = sum(ram, (x) => x.c), allUses = sum(all, (x) => x.c);
const touched = (x: X, n: number) => 1 - Math.pow(1 - x.p, n * K);

console.log(`model ${MODEL.split(/[\\/]/).pop()}: ${layerBytes.size} MoE layers x ${NE} experts, ${K} a token; profile ${PROFILE.split(/[\\/]/).pop()} ${(allUses / K / layerBytes.size / 1e6).toFixed(2)}M tokens`);
console.log(`card: ${VRAM_N} experts ${(sum(vram, (x) => x.b) / GiB).toFixed(2)} GiB, ${(100 * sum(vram, (x) => x.c) / allUses).toFixed(1)}% of uses; RAM side ${ram.length} experts ${(ramBytes / GiB).toFixed(2)} GiB, ${(100 * ramUses / allUses).toFixed(1)}% of uses`);
for (const n of READS) console.log(`  a ${n}-token read touches ${(sum(ram, (x) => x.b * touched(x, n)) / MiB).toFixed(0)} MiB of the RAM side (${(100 * sum(ram, (x) => x.b * touched(x, n)) / ramBytes).toFixed(1)}%)`);
const rows: any[] = [];
for (const g of GIBS) {
  const hot: X[] = [];
  let b = 0;
  for (const x of ram) { if (b + x.b > g * GiB) break; hot.push(x); b += x.b; }
  const row: any = { gib: g, experts: hot.length, decode_pct: +(100 * sum(hot, (x) => x.c) / ramUses).toFixed(1) };
  for (const n of READS) row[`read${n}_pct`] = +(100 * sum(hot, (x) => x.b * touched(x, n)) / sum(ram, (x) => x.b * touched(x, n))).toFixed(1);
  rows.push(row);
  console.log(`hottest ${g} GiB (${hot.length} experts): decode ${row.decode_pct}% of RAM-side uses; ` +
    READS.map((n) => `${n}-token read ${row[`read${n}_pct`]}% of its RAM-side bytes`).join(", "));
}
console.log(JSON.stringify({ model: MODEL, profile: PROFILE, vram_n: VRAM_N, ram_gib: +(ramBytes / GiB).toFixed(2), rows }));

// --spans <out>: the RAM-side experts' byte ranges in the files, layer by layer (gate, up, down of each expert), for
// bench/cold_read_sim.cpp.  Lines: "F <index> <path>", then "<layer> <file> <offset> <bytes>".  --max-gib stops after
// the layer that passes that many GiB (a smaller copy of the cold read on another model's file).
const SPANS = arg("spans", "");
if (SPANS) {
  const maxB = Number(arg("max-gib", "1e9")) * GiB;
  const where = new Map<string, { file: number; off: number; bytes: number }>();
  const files: string[] = [];
  for (const s of shards.sort()) {
    const g = readGguf(s); const fi = files.push(s) - 1;
    for (const [name, b] of Object.entries(g.bytes)) where.set(name, { file: fi, off: g.dataStart + g.offs[name], bytes: b });
  }
  const ramSet = new Set(ram.map((x) => `${x.l} ${x.e}`));
  const out: string[] = files.map((f, i) => `F ${i} ${f}`);
  let total = 0;
  for (const l of [...layerBytes.keys()].sort((a, b) => a - b)) {
    if (total > maxB) break;
    const ts = ["gate", "up", "down"].map((k) => where.get(`blk.${l}.ffn_${k}_exps.weight`)).filter(Boolean) as { file: number; off: number; bytes: number }[];
    for (let e = 0; e < NE; e++) {
      if (!ramSet.has(`${l} ${e}`)) continue;
      for (const t of ts) { const per = t.bytes / NE; out.push(`${l} ${t.file} ${t.off + e * per} ${per}`); total += per; }
    }
  }
  await Bun.write(SPANS, out.join("\n") + "\n");
  console.log(`spans: ${out.length - files.length} ranges, ${(total / GiB).toFixed(2)} GiB -> ${SPANS}`);
}
