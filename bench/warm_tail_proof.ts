// Inside one RTX 3070 lease: (A) two clients' first chats after a load (OpenCode in T3 and `opencode run`: their kept
// starts share 1,983 of ~3,600 tokens), base server.py vs a new one: does each first chat reuse its client's start, what
// do the kept starts cost a lone chat (experts in VRAM, decode tok/s), and how long does a chat at ready / +3 s / +8 s
// or with a start nothing kept wait for the warm reads? (B) the read's tail: a ~19.6K-token first chat with no kept start (two passes, or one with
// STRATA_READ_TAIL_CALLS), alone and with a short chat of another client arriving 2.5 s (inside the first 16,384-token
// piece) and 6.8 s (where the tail's own pass runs) after it: who waits longer?
//   compute run --need rtx3070 -- bun bench/warm_tail_proof.ts --exe <strata-poly> --new-terminal <PolyStrata>/terminal
//       [--parts A,B] [--reps 2] [--tail 4]
// Starts: bench/fixtures/warm_starts/{t3-opencode,opencode-run}.warm-start (local: *.warm-start is not in git).
// Each run is bench/reload_first_chat.py (process-cold, the gateway's start); prints a table, writes
// bench/logs/warm_tail_proof/<time>.json.
import { spawnSync } from "node:child_process";
import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const ROOT = resolve(import.meta.dir, "..");
const RFC = join(ROOT, "bench/logs/reload_first_chat");
const opt = (f: string, d: string) => { const i = process.argv.indexOf(f); return i > 0 ? process.argv[i + 1] : d; };
const exe = opt("--exe", ""), newTerm = opt("--new-terminal", ""), parts = opt("--parts", "A,B").split(",");
const reps = Number(opt("--reps", "2")), tail = opt("--tail", "4");
if (!exe || !newTerm) { console.error("usage: --exe <strata-poly> --new-terminal <terminal dir>"); process.exit(2); }
const W = (n: string) => join(ROOT, "bench/fixtures/warm_starts", `${n}.warm-start`);
const T3 = W("t3-opencode"), OC = W("opencode-run");
const stamp = new Date().toISOString().replace(/[-:]/g, "").replace("T", "-").slice(0, 15);
const rows: any[] = [];

function run(tag: string, args: string[], env: Record<string, string> = {}) {
  const t0 = Date.now();
  const r = spawnSync("python", ["bench/reload_first_chat.py", "--binary", exe, "--tag", tag,
    ...(args.includes("--shape") ? [] : ["--shape", "gw19k"]), ...(args.includes("--runs") ? [] : ["--runs", "2:0"]), ...args], { cwd: ROOT, stdio: "inherit", env: { ...process.env, ...env, GPU_LOCK_OWNER: `warm_tail_proof-${stamp}` } });
  if (r.status !== 0) { console.error(`warm_tail_proof: ${tag} failed (exit ${r.status})`); process.exit(r.status ?? 1); }
  const f = readdirSync(RFC).filter((x) => x.endsWith(`-${tag}.json`)).map((x) => join(RFC, x))
    .filter((p) => statSync(p).mtimeMs >= t0 - 1000).sort().pop()!;
  const rec = JSON.parse(readFileSync(f, "utf-8")).runs[0];
  const out = (c: any) => c ? Math.min(...["first_reasoning_s", "first_tool_s", "first_content_s"].map((k) => c[k]).filter((x: any) => typeof x === "number")) : null;
  const t = rec.chat?.timings || {};
  const log: string[] = rec.engine_log || [];
  const experts = (re: RegExp) => { const m = log.map((l) => re.exec(l)).filter(Boolean).pop(); return m ? Number(m[1]) : null; };
  const row = { tag, file: f, ready_s: rec.ready_s, warm_start: rec.warm_start, first_out_s: out(rec.chat),
    experts_loaded: experts(/(\d+) of \d+ routed experts in VRAM/), experts_last: experts(/expert cache \d+ -> (\d+) experts/),
    decode_tok_s: t.predicted_per_second, text: `${rec.chat?.reasoning_chars}|${(rec.chat?.content || "").length}|${JSON.stringify(rec.chat?.tool_calls || []).length}`,
    pinned: log.filter((l) => l.includes("pinned in host RAM")).length,
    reused: t.cache_n, read: t.prompt_n, prefill_s: t.prompt_ms ? +(t.prompt_ms / 1000).toFixed(2) : null,
    second_after_s: rec.second?.after_s, second_first_out_s: out(rec.second),
    walls: (rec.engine_log || []).filter((l: string) => l.includes("read's wall")).map((l: string) => l.slice(l.indexOf("turns"), l.indexOf("turns") + 60)) };
  rows.push(row);
  console.log(`[warm_tail_proof] ${tag}: first output ${row.first_out_s} s, reused ${row.reused} + read ${row.read}, warm ${row.warm_start}` +
    (row.second_after_s ? `; second chat at +${row.second_after_s} s: first output ${row.second_first_out_s} s` : ""));
}

if (parts.includes("A"))   // T3's start the most used (read first), opencode run's second
  for (const [arm, term] of [["base", ""], ["new", newTerm]] as const)
    for (const [name, start, after, shape] of [["t3-at0", T3, 0, "gw19k"], ["oc-at0", OC, 0, "gw19k"], ["t3-at3", T3, 3, "gw19k"],
      ["t3-at8", T3, 8, "gw19k"], ["oc-at0b", OC, 0, "gw19k"], ["fresh-at0", T3, 0, "14k"]] as const)
      run(`wsA-${arm}-${name}`, ["--start", start, "--keep", `${T3},${OC}`, "--runs", `2:${after}`, "--shape", shape,
        ...(term ? ["--terminal", term] : [])]);
if (parts.includes("B"))
  for (let r = 0; r < reps; r++)
    for (const second of [0, 2.5, 6.8])
      for (const [arm, env] of [["two", {}], ["tail", { STRATA_READ_TAIL_CALLS: tail }]] as const)
        run(`wsB-${arm}-s${second}-${r}`, ["--start", OC, "--keep", "", ...(second ? ["--second", String(second)] : [])], env);

const dir = join(ROOT, "bench/logs/warm_tail_proof");
mkdirSync(dir, { recursive: true });
writeFileSync(join(dir, `${stamp}.json`), JSON.stringify({ exe, newTerm, reps, tail, rows }, null, 1));
console.log(`\n=== warm_tail_proof ${stamp}`);
for (const r of rows) console.log(`${r.tag.padEnd(26)} out ${String(r.first_out_s).padStart(7)}  reused ${String(r.reused).padStart(6)}  read ${String(r.read).padStart(6)}  prefill ${String(r.prefill_s).padStart(6)}` +
  `  experts ${r.experts_loaded}/${r.experts_last}  decode ${r.decode_tok_s}  pinned ${r.pinned}  text ${r.text}` +
  (r.second_after_s ? `  second +${r.second_after_s}: ${r.second_first_out_s}` : ""));
console.log(`wrote ${join(dir, `${stamp}.json`)}`);
