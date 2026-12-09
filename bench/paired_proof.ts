// Paired promotion proof on the RTX 3070: base vs new strata-poly, cold xhigh first_tool_probe interleaved + follow_ab decode on identical forced tokens, one summary.
//
//   compute run --need rtx3070 -- bun bench/paired_proof.ts --base <base exe> --new <new exe> --tag trackj [--reps 3]
//       [--base-extra "--batch 3"] [--new-extra "--batch 4 --batch-mtp"]   (config arms on one exe)
//
// Runs `bench/first_tool_probe.py --turns 2 --parallel 3` alternating base/new for --reps rounds, then
// `bench/follow_ab.py --repeat <reps> --as-served` (latest's --batch and env, from checkpoints.json) on the sd-base3 turn-2 fixture, then prints per-arm medians
// and writes bench/logs/paired_proof/<tag>-<time>.json. Each step streams its own output and the run stops at the
// first failing step with that step's exit code (75 from compute = Jon took the card back).
//
// Each rep also runs a real OpenCode first chat on each arm (`bench/reload_first_chat.py --shape gw19k --follow
// --runs 2:0`), and the same with the PLE table out of the file cache and the engine started at Low disk priority as
// Task Scheduler starts the gateway (`--runs 2:0:plecoldlow`; a cold table once cost 20-34 s): ~19K tokens after the gateway's own warm-start prefix (OpenCode's tools) sent at ready, as the chat that makes the gateway load the model comes,
// inside the warm start; then its ~3.9K-token next turn. (2026-12-09 04:32: 42.3 s to first reasoning against this
// bench's 6.5 s.) The proof fails (exit 3) when the new arm's median first output there (thinking, a tool call or text) is over --first-chat-max-s
// (default 15). --base-terminal / --new-terminal: another PolyStrata checkout's terminal/ for that arm (server.py).
import { spawnSync } from "node:child_process";
import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const ROOT = resolve(import.meta.dir, "..");
const LOGS = join(ROOT, "bench", "logs");
const FOLLOW_FIXTURE = "bench/logs/decode_probe/sd-base3-20261206-202209.json";

function arg(name: string, dflt?: string): string {
  const i = process.argv.indexOf(`--${name}`);
  if (i >= 0 && process.argv[i + 1]) return process.argv[i + 1];
  if (dflt !== undefined) return dflt;
  console.error(`paired_proof: missing --${name}\nusage: bun bench/paired_proof.ts --base <exe> --new <exe> --tag <name> [--reps 3]`);
  process.exit(2);
}
const base = arg("base"), neu = arg("new"), tag = arg("tag"), reps = Number(arg("reps", "3"));
// --new-env K=V (repeatable): environment for the new arm alone (an opt-in switch of the new binary, e.g.
// STRATA_POLY_MIRROR=lazy); --cold: every probe starts with the model's files out of the file cache
const newEnv = process.argv.flatMap((x, i) => (x === "--new-env" && process.argv[i + 1] ? [process.argv[i + 1]] : []));
const cold = process.argv.includes("--cold");
// --base-extra / --new-extra "<engine flags>": config arms (same exe, e.g. "--batch 4 --batch-mtp"): first_tool_probe
// --extra and follow_ab --arm-extra, each replacing latest's value of that flag
const extraOf: Record<string, string> = { base: arg("base-extra", ""), new: arg("new-extra", "") };
const termOf: Record<string, string> = { base: arg("base-terminal", ""), new: arg("new-terminal", "") };
const firstChatMax = Number(arg("first-chat-max-s", "15"));
const RFC = join(LOGS, "reload_first_chat");

function run(label: string, cmd: string[]): number {
  const t0 = performance.now();
  console.log(`\n=== ${label}: ${cmd.join(" ")}`);
  const r = spawnSync(cmd[0], cmd.slice(1), { cwd: ROOT, stdio: "inherit", env: { ...process.env, GPU_LOCK_OWNER: `paired_proof-${tag}` } });
  const code = r.status ?? 1;
  console.log(`=== ${label}: exit ${code} in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  if (code !== 0) { console.error(`paired_proof: ${label} failed (exit ${code}); stopping`); process.exit(code); }
  return code;
}

function newest(dir: string, re: RegExp, after: number): string {
  const hits = readdirSync(dir).filter((f) => re.test(f)).map((f) => join(dir, f))
    .filter((p) => statSync(p).mtimeMs >= after).sort((a, b) => statSync(b).mtimeMs - statSync(a).mtimeMs);
  if (!hits.length) { console.error(`paired_proof: no ${re} in ${dir} written by this run`); process.exit(1); }
  return hits[0];
}
const med = (xs: number[]) => { const s = xs.filter((x) => Number.isFinite(x)).sort((a, b) => a - b); return s.length ? s[Math.floor((s.length - 1) / 2)] : NaN; };

const arms = { base, new: neu } as const;
const probes: Record<string, any[]> = { base: [], new: [] };
const firstChats: Record<string, any[]> = { base: [], new: [] };
// the same first chat with the PLE table (shard 2) out of the file cache and the engine started at Low disk priority, as
// Task Scheduler starts the gateway: a 15K read's PLE layer waited 20-34 s that way (2026-12-09), ~1.8 s at Normal
const pleCold: Record<string, any[]> = { base: [], new: [] };
for (let r = 1; r <= reps; r++) {
  for (const [name, exe] of Object.entries(arms)) {
    const t = `${tag}-${name}-r${r}`, start = Date.now();
    const env = name === "new" ? newEnv.flatMap((kv) => ["--env", kv]) : [];
    run(`probe ${name} rep ${r}`, ["python", "bench/first_tool_probe.py", "--binary", exe, "--tag", t, "--turns", "2", "--parallel", "3",
      ...env, ...(cold ? ["--cold"] : []), ...(extraOf[name] ? ["--extra", extraOf[name]] : [])]);
    const f = newest(join(LOGS, "first_tool_probe"), new RegExp(`^${t}-\\d{8}-\\d{6}\\.json$`), start - 1000);
    probes[name].push({ file: f, ...JSON.parse(readFileSync(f, "utf-8")) });
    const fc = `${tag}-${name}-r${r}`, fcStart = Date.now();
    const fcEnv = name === "new" ? Object.fromEntries(newEnv.map((kv) => kv.split(/=(.*)/s).slice(0, 2))) : {};
    const r2 = spawnSync("python", ["bench/reload_first_chat.py", "--binary", exe, "--shape", "gw19k", "--follow",
      "--runs", "2:0", "--tag", fc, ...(termOf[name] ? ["--terminal", termOf[name]] : []),
      ...(extraOf[name] ? ["--extra", extraOf[name]] : [])],
      { cwd: ROOT, stdio: "inherit", env: { ...process.env, ...fcEnv, GPU_LOCK_OWNER: `paired_proof-${tag}` } });
    if (r2.status !== 0) { console.error(`paired_proof: first chat ${name} rep ${r} failed (exit ${r2.status}); stopping`); process.exit(r2.status ?? 1); }
    const ff = newest(RFC, new RegExp(`^\\d{8}-\\d{6}-${fc}\\.json$`), fcStart - 1000);
    firstChats[name].push({ file: ff, ...JSON.parse(readFileSync(ff, "utf-8")).runs[0] });
    const pc = `${fc}-plecold`, pcStart = Date.now();
    const r3 = spawnSync("python", ["bench/reload_first_chat.py", "--binary", exe, "--shape", "gw19k",
      "--runs", "2:0:plecoldlow", "--tag", pc, ...(termOf[name] ? ["--terminal", termOf[name]] : []),
      ...(extraOf[name] ? ["--extra", extraOf[name]] : [])],
      { cwd: ROOT, stdio: "inherit", env: { ...process.env, ...fcEnv, GPU_LOCK_OWNER: `paired_proof-${tag}` } });
    if (r3.status !== 0) { console.error(`paired_proof: cold-table first chat ${name} rep ${r} failed (exit ${r3.status}); stopping`); process.exit(r3.status ?? 1); }
    const pf = newest(RFC, new RegExp(`^\\d{8}-\\d{6}-${pc}\\.json$`), pcStart - 1000);
    pleCold[name].push({ file: pf, ...JSON.parse(readFileSync(pf, "utf-8")).runs[0] });
  }
}
const fStart = Date.now();
run("follow_ab", ["python", "bench/follow_ab.py", "--from", FOLLOW_FIXTURE, "--turn", "2", "--repeat", String(reps),
  "--as-served", "--arm", `base=${base}`, "--arm", `new=${neu}`, ...newEnv.flatMap((kv) => ["--arm-env", `new=${kv}`]),
  ...Object.entries(extraOf).filter(([, x]) => x).flatMap(([n, x]) => ["--arm-extra", `${n}=${x}`])]);
const followFile = newest(join(LOGS, "follow_ab"), /^\d{8}-\d{6}\.json$/, fStart - 1000);
const follow = JSON.parse(readFileSync(followFile, "utf-8"));

const firstOut = (c: any) => Math.min(...["first_reasoning_s", "first_tool_s", "first_content_s"]
  .map((k) => c.chat?.[k]).filter((x: any) => typeof x === "number"));
const summary: Record<string, any> = {};
for (const name of Object.keys(arms)) {
  const ps = probes[name];
  const done3 = (p: any) => p.parallel?.length ? Math.max(...p.parallel.map((x: any) => x.wall_s)) : NaN;
  const fr = follow.runs.filter((x: any) => x.arm === name);
  summary[name] = {
    first_reasoning_s: ps.map((p) => p.turns[0].first_reasoning_s),
    first_tool_s: ps.map((p) => p.turns[0].first_tool_s),
    read_tok_s: ps.map((p) => p.turns[0].timings?.prompt_per_second),
    turn2_first_reasoning_s: ps.map((p) => p.turns[1]?.first_reasoning_s),
    chats3_done_s: ps.map(done3),
    engine_peak_ws_gib: ps.map((p) => p.engine_peak_ws_gib),
    engine_peak_private_gib: ps.map((p) => p.engine_peak_private_gib),
    min_free_ram_gib: ps.map((p) => p.min_free_ram_gib),
    engine_pinned_mib: ps.map((p) => p.wddm_peak?.engine_pinned_mib),
    server_ready_s: ps.map((p) => p.server_health_s),
    decode_tok_s: fr.map((x: any) => x.decode_tok_s),
    follow_prompt_tok_s: fr.map((x: any) => x.prompt_tok_s),
    first_chat_ready_s: firstChats[name].map((c) => c.ready_s),
    first_chat_warm_start: firstChats[name].map((c) => c.warm_start),   // "stopped" = the chat met it mid-read
    // the first thing the user sees: thinking, or a tool call / text the model starts with no thinking (it did, 5:35 AM)
    first_chat_first_out_s: firstChats[name].map(firstOut),
    first_chat_read_tok_s: firstChats[name].map((c) => c.chat?.timings?.prompt_per_second),
    first_chat_turn2_reasoning_s: firstChats[name].map((c) => c.follow?.first_reasoning_s),
    ple_cold_first_out_s: pleCold[name].map(firstOut),
    same_text: fr.every((x: any) => x.same_text),
  };
}
console.log(`\n=== paired proof ${tag}: medians (all reps)  base -> new`);
for (const k of Object.keys(summary.base)) {
  if (k === "same_text" || k === "first_chat_warm_start") continue;
  const b = summary.base[k], n = summary.new[k];
  console.log(`${k.padEnd(24)} ${med(b).toFixed(2).padStart(8)} -> ${med(n).toFixed(2).padStart(8)}   [${b.join(" / ")}] -> [${n.join(" / ")}]`);
}
console.log(`same_text                base ${summary.base.same_text}, new ${summary.new.same_text}`);
console.log(`first_chat_warm_start    [${summary.base.first_chat_warm_start.join(" / ")}] -> [${summary.new.first_chat_warm_start.join(" / ")}]`);
const outDir = join(LOGS, "paired_proof");
mkdirSync(outDir, { recursive: true });
const stamp = new Date().toISOString().replace(/[-:]/g, "").replace("T", "-").slice(0, 15);
const out = join(outDir, `${tag}-${stamp}.json`);
const firstChatMed = med(summary.new.first_chat_first_out_s);
const pleColdMed = med(summary.new.ple_cold_first_out_s);
const firstChatOk = firstChatMed <= firstChatMax && pleColdMed <= firstChatMax;
writeFileSync(out, JSON.stringify({ tag, base, new: neu, reps, follow_file: followFile, probe_files: { base: probes.base.map((p) => p.file), new: probes.new.map((p) => p.file) },
  first_chat_files: { base: firstChats.base.map((c) => c.file), new: firstChats.new.map((c) => c.file) },
  ple_cold_files: { base: pleCold.base.map((c) => c.file), new: pleCold.new.map((c) => c.file) }, first_chat_max_s: firstChatMax, first_chat_ok: firstChatOk, summary }, null, 1));
console.log(`wrote ${out}`);
if (!firstChatOk) {
  console.error(`paired_proof: FAIL: the new arm's OpenCode first chat shows its first output in ${firstChatMed.toFixed(1)} s, ` +
    `${pleColdMed.toFixed(1)} s with the PLE table cold (medians); the bar is ${firstChatMax} s`);
  process.exit(3);
}
