// One 3070 session that carries a many-chat config's promotion proof (~21 min): live config vs candidate on one exe.
//
//   compute run --need rtx3070 -- bun bench/multichat_promo.ts --exe <strata-poly.exe> --tag <t>
//       [--cand-batch 4] [--cand-flags "--batch-mtp"] [--reps 4] [--probe-reps 3]
//       [--cand-exe <other exe>] [--cand-env K=V,K=V] [--steps 1,2,3,4,5]   (steps run in the order given: 5,4,1,3 =
//       correctness first for a binary that has never run on a card)
// 5. (with --cand-exe) same text: tools/poly_bench.py --chats 1..cand-batch --pinned --gpu-experts 800 on the live exe
//    at --batch <cand-batch> and on the candidate: every chat's greedy-text hash must be equal. Not the lone turn's:
//    its guesses are timed (DraftPolicy counts each round's ms), so its greedy text can fork between two runs of one
//    build (live 3 slots d913.. twice, 1 slot 6561..; lazy 369d.. then b80a..); step 3's forced tokens check that path.
//
// 1. bench/multichat_ab.ts: 1/2/3 chats live (latest's --batch 3) vs 1/2/3/4 chats candidate (--batch <cand-batch> +
//    cand-flags), arms alternated rep by rep.
// 2. bench/check_batch_local.py --k 2,3,4 (+ cand-flags): every chat's tokens equal its solo greedy answer, pinned.
// 3. bench/paired_proof.ts --new-extra "--batch <cand-batch> <cand-flags>": cold xhigh first reasoning / first tool /
//    15K read / turn 2 / 3 chats at once, and solo decode on forced tokens, live vs candidate.
// 4. tools/poly_bench.py --chats <cand-batch> with 15K-token chats, 3 turns each, then a fresh 15K solo turn: no
//    refusal, where the expert cache and VRAM ended (vram_guard_last, readings).
// Stops at the first failing step (exit 75 = Jon took the card back). Logs: bench/logs/multichat_promo/<tag>.log
// + each tool's own files; the live gateway parks for the lease and reloads by itself when it ends.
import { spawnSync } from "node:child_process";
import { mkdirSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";

const ROOT = resolve(import.meta.dir, "..");
function arg(name: string, dflt?: string): string {
  const i = process.argv.indexOf(`--${name}`);
  if (i >= 0 && process.argv[i + 1] !== undefined) return process.argv[i + 1];
  if (dflt !== undefined) return dflt;
  console.error(`multichat_promo: missing --${name}`);
  process.exit(2);
}
const exe = resolve(arg("exe")), tag = arg("tag"), candBatch = arg("cand-batch", "4"), candFlags = arg("cand-flags", "--batch-mtp");
const reps = arg("reps", "4"), probeReps = arg("probe-reps", "3");
const candExe = resolve(arg("cand-exe", exe)), candEnv = arg("cand-env", "").split(",").filter(Boolean);
const steps = arg("steps", "1,2,3,4,5").split(",");
mkdirSync(join(ROOT, "bench", "logs", "multichat_promo"), { recursive: true });
const candChats = Array.from({ length: Number(candBatch) }, (_, i) => i + 1).join(",");
const t0 = performance.now();

function step(label: string, cmd: string[]): void {
  const s = performance.now();
  console.log(`\n##### ${label} (${((s - t0) / 60000).toFixed(1)} min in): ${cmd.join(" ")}`);
  const r = spawnSync(cmd[0], cmd.slice(1), { cwd: ROOT, stdio: "inherit" });
  const code = r.status ?? 1;
  console.log(`##### ${label}: exit ${code} in ${((performance.now() - s) / 60000).toFixed(1)} min`);
  if (code !== 0) { console.error(`multichat_promo: ${label} failed; stopping`); process.exit(code); }
}

const STEP: Record<string, () => void> = {};
STEP["1"] = () => step("1 many-chat A/B", ["bun", "bench/multichat_ab.ts", "--tag", `${tag}-ab`, "--reps", reps, "--parity-reps", "0",
  "--chats", "1,2,3", "--arm", `live=${exe}`, "--arm", `cand=${candExe}`, "--arm-chats", `cand=${candChats}`,
  ...candFlags.split(" ").filter(Boolean).flatMap((f) => ["--arm-extra", `cand=${f}`]),
  ...candEnv.flatMap((kv) => ["--arm-env", `cand=${kv}`])]);
STEP["2"] = () => step("2 parity", ["python", "bench/check_batch_local.py", "--bin", candExe, "--k", `2,3,${candBatch}`, "--max-new", "128",
  ...candFlags.split(" ").filter(Boolean), "--log-dir", join(ROOT, "bench", "logs", "multichat_promo", `${tag}-parity`)]);
STEP["3"] = () => step("3 alone (paired proof)", ["bun", "bench/paired_proof.ts", "--base", exe, "--new", candExe, "--tag", `${tag}-alone`,
  "--reps", probeReps, "--new-extra", `--batch ${candBatch} ${candFlags}`.trim(), ...candEnv.flatMap((kv) => ["--new-env", kv])]);
STEP["4"] = () => step("4 long chats", ["python", "tools/poly_bench.py", "--bin", candExe, "--chats", candBatch, "--chat-prompt-tokens", "15000",
  "--chat-turns", "3", "--prompt-tokens", "14800", "--max-tokens", "128", "--solo-after", "--keep-log",
  "--env", "STRATA_STEP_STATS=1", "--env", "STRATA_VRAM_TRACE=1", ...candEnv.flatMap((kv) => ["--env", kv]),
  ...candFlags.split(" ").filter(Boolean).map((f) => `--extra-arg=${f}`),
  "--json-out", join(ROOT, "bench", "logs", "multichat_promo", `${tag}-long.json`), "--label", `${tag}-long`]);
STEP["5"] = () => {
  if (candExe === exe) return;
  const hashes: Record<string, any> = {};
  for (const [name, bin, env] of [["live", exe, [] as string[]], ["cand", candExe, candEnv]] as const) {
    const out = join(ROOT, "bench", "logs", "multichat_promo", `${tag}-text-${name}.json`);
    step(`5 same text (${name})`, ["python", "tools/poly_bench.py", "--bin", bin, "--chats", candChats, "--pinned", "--gpu-experts", "800",
      "--prompt-tokens", "14800", "--max-tokens", "128", "--json-out", out, "--label", `${tag}-text-${name}`,
      ...candFlags.split(" ").filter(Boolean).map((f) => `--extra-arg=${f}`), ...env.flatMap((kv) => ["--env", kv])]);
    const d = JSON.parse(readFileSync(out, "utf-8"));
    hashes[name] = [...Object.values(d.chats).flatMap((c: any) => c.per_chat.map((p: any) => p.ids_sha12))];
  }
  const same = JSON.stringify(hashes.live) === JSON.stringify(hashes.cand);
  console.log(`##### 5 same text: ${same ? "PASS" : "FAIL"} live ${hashes.live.join(",")} | cand ${hashes.cand.join(",")}`);
  if (!same) process.exit(4);
};
for (const k of steps) { if (!STEP[k]) { console.error(`multichat_promo: no step ${k}`); process.exit(2); } STEP[k](); }
console.log(`\nmultichat_promo ${tag}: steps ${steps.join(",")} passed in ${((performance.now() - t0) / 60000).toFixed(1)} min`);
