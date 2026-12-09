// Many-chat A/B on the RTX 3070: arms of `tools/poly_bench.py --chats` alternated rep by rep, per-arm medians of
// total tok/s at each chat count, solo decode, the 15K read and the solo turn after the chats, in one summary.
//
//   compute run --need rtx3070 -- bun bench/multichat_ab.ts --tag <name> --reps 3 [--chats 1,2,3,4,8]
//       --arm base=<exe> --arm new=<exe> [--arm-env new=K=V ...] [--arm-extra "new=--batch-mtp"] [--parity-reps 1]
//       [--arm-chats live3=1,2,3]
//
// Arms run base, new, ..., then again in the same order each rep, so a PC whose speed drifts hits every arm alike.
// Rep 1 (or --parity-reps N) also answers each chat alone and checks its tokens (`same_as_solo`). Every run writes
// bench/logs/multichat_ab/<tag>-<arm>-r<rep>.json; the summary goes to bench/logs/multichat_ab/<tag>.json. The run
// stops at the first failing step with its exit code (75 from compute = Jon took the card back). At the end the
// gateway is asked to load its model again (POST /admin/load), as poly_bench unloaded an idle one.
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const ROOT = resolve(import.meta.dir, "..");
const OUT = join(ROOT, "bench", "logs", "multichat_ab");
const GATEWAY = process.env.QWEN4_GATEWAY_URL ?? "http://127.0.0.1:11435";

function args(name: string): string[] {
  const out: string[] = [];
  for (let i = 0; i < process.argv.length; i++) if (process.argv[i] === `--${name}` && process.argv[i + 1]) out.push(process.argv[++i]);
  return out;
}
function one(name: string, dflt?: string): string {
  const v = args(name)[0] ?? dflt;
  if (v === undefined) {
    console.error(`multichat_ab: missing --${name}\nusage: bun bench/multichat_ab.ts --tag <name> --arm a=<exe> --arm b=<exe> [--reps 3]`);
    process.exit(2);
  }
  return v;
}
const split = (s: string) => { const i = s.indexOf("="); return [s.slice(0, i), s.slice(i + 1)] as const; };

const tag = one("tag"), reps = Number(one("reps", "3")), chats = one("chats", "1,2,3,4,8");
const parityReps = Number(one("parity-reps", "1")), maxTokens = one("max-tokens", "128");
const arms = args("arm").map(split);
if (arms.length < 1) { console.error("multichat_ab: give at least one --arm name=<exe>"); process.exit(2); }
const envOf: Record<string, string[]> = {}, extraOf: Record<string, string[]> = {};
for (const [a, kv] of args("arm-env").map(split)) (envOf[a] ??= []).push(kv);
for (const [a, ex] of args("arm-extra").map(split)) (extraOf[a] ??= []).push(...ex.split(" ").filter(Boolean));
// --arm-chats live3=1,2,3: that arm's own chat counts (poly_bench runs --batch max(N, 3): 1,2,3 = latest's --batch 3)
const chatsOf: Record<string, string> = Object.fromEntries(args("arm-chats").map(split));
for (const [name, exe] of arms) if (!existsSync(exe)) { console.error(`multichat_ab: ${name}: no ${exe}`); process.exit(2); }
mkdirSync(OUT, { recursive: true });

function run(label: string, cmd: string[]): void {
  const t0 = performance.now();
  console.log(`\n=== ${label}: ${cmd.join(" ")}`);
  const r = spawnSync(cmd[0], cmd.slice(1), { cwd: ROOT, stdio: "inherit" });
  const code = r.status ?? 1;
  console.log(`=== ${label}: exit ${code} in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  if (code !== 0) { console.error(`multichat_ab: ${label} failed (exit ${code}); stopping`); finish(); process.exit(code); }
}

// the model the gateway runs now: poly_bench unloads an idle gateway, and finish() loads this one again
const gatewayModel: string | null = (() => {
  const r = spawnSync("curl", ["-s", "-m", "5", `${GATEWAY}/health`], { encoding: "utf-8" });
  try { return JSON.parse(r.stdout).running ?? null; } catch { return null; }
})();
console.log(`gateway runs ${gatewayModel ?? "nothing"} now`);
const results: Record<string, any[]> = Object.fromEntries(arms.map(([n]) => [n, []]));
function finish(): void {
  const med = (xs: number[]) => { const s = xs.filter((x) => Number.isFinite(x)).sort((a, b) => a - b); return s.length ? s[Math.floor((s.length - 1) / 2)] : NaN; };
  const ns = [...new Set([chats, ...Object.values(chatsOf)].flatMap((c) => c.split(",")))].sort((a, b) => +a - +b);
  const summary: Record<string, any> = {};
  for (const [name] of arms) {
    const rs = results[name];
    if (!rs.length) continue;
    const s: Record<string, any> = {
      runs: rs.length,
      solo_decode_tok_s: rs.map((r) => r.solo?.decode_tps),
      solo_read_tok_s: rs.map((r) => r.solo?.prompt_tps),
      solo_after_decode_tok_s: rs.map((r) => r.solo_after?.decode_tps),
      vram_experts_at_load: rs.map((r) => r.vram_experts_at_load),
      vram_guard_cuts: rs.map((r) => r.vram_guard_cuts),
      logs: rs.map((r) => r.log_path),
      ram_read_gbs_12: rs.map((r) => r.ram_read_gbs?.["12"] ?? r.ram_read_gbs?.[12]),
      parity: rs.flatMap((r) => Object.entries(r.chats ?? {}).flatMap(([n, c]: [string, any]) =>
        c.per_chat.filter((p: any) => p.same_as_solo !== undefined).map((p: any) => `${n}:${p.same_as_solo}/${p.tokens}`))),
    };
    for (const n of ns) {
      s[`total_${n}`] = rs.map((r) => r.chats?.[n]?.total_tok_s);
      s[`e2e_${n}`] = rs.map((r) => r.chats?.[n]?.e2e_tok_s);
    }
    s.step_stats = rs.map((r) => r.step_stats ?? []);
    summary[name] = s;
  }
  writeFileSync(join(OUT, `${tag}.json`), JSON.stringify({ tag, chats, reps, arms, env: envOf, extra: extraOf, summary }, null, 1));
  console.log(`\n=== multichat A/B ${tag}: medians over reps (${arms.map(([n]) => n).join(" | ")})`);
  const keys = ["solo_decode_tok_s", "solo_read_tok_s", "solo_after_decode_tok_s", ...ns.flatMap((n) => [`total_${n}`, `e2e_${n}`])];
  for (const k of keys) console.log(`${k.padEnd(26)} ${arms.map(([n]) => String(summary[n] ? med(summary[n][k]) : "-").padStart(8)).join(" ")}   all: ${arms.map(([n]) => JSON.stringify(summary[n]?.[k] ?? [])).join(" | ")}`);
  console.log(`summary: ${join(OUT, `${tag}.json`)}`);
  // the gateway unloaded its idle model for the run: load it again (its own guard decides whether it may)
  if (!gatewayModel) { console.log("gateway ran no model before: nothing to load"); return; }
  try {
    const r = spawnSync("curl", ["-s", "-m", "120", "-X", "POST", "-H", "Content-Type: application/json", "-d",
      JSON.stringify({ model: gatewayModel }), `${GATEWAY}/admin/load`], { encoding: "utf-8" });
    console.log(`gateway /admin/load: ${(r.stdout || r.stderr || "").slice(0, 300)}`);
  } catch (e) { console.log(`gateway /admin/load failed: ${e}`); }
}

for (let r = 1; r <= reps; r++) {
  for (const [name, exe] of arms) {
    const out = join(OUT, `${tag}-${name}-r${r}.json`);
    const cmd = ["python", "tools/poly_bench.py", "--bin", exe, "--chats", chatsOf[name] ?? chats, "--prompt-tokens", "14800",
      "--max-tokens", maxTokens, "--solo-after", "--json-out", out, "--keep-log", "--label", `${tag}-${name}`,
      "--env", "STRATA_STEP_STATS=1", ...(r <= parityReps ? ["--parity"] : []),
      ...(envOf[name] ?? []).flatMap((kv) => ["--env", kv]), ...(extraOf[name] ?? []).map((x) => `--extra-arg=${x}`)];
    run(`${name} rep ${r}`, cmd);
    results[name].push(JSON.parse(readFileSync(out, "utf-8")));
  }
}
finish();
