// Long multi-turn chats at once on the 3070: does any conversation get lost? Each arm runs tools/poly_bench.py --chats
// with 15K-token chats, 3 turns each, then a fresh 15K solo turn, and passes when every request answers (no ERR).
//
//   compute run --need rtx3070 -- bun bench/long_chats_check.ts --exe <strata-poly.exe> --tag <t>
//       [--arms live-stagger,live-together,mtp-stagger,b4-stagger]
//
// Arms: live-* = latest's exact args (--batch 3, 3 chats); mtp-* adds --batch-mtp; b4-* = --batch 4 with 4 chats;
// *-stagger sends each chat once the one before has written 16 tokens, *-together sends all at once. A failing
// live-* arm stops the run at once (a bug in what is served today); other arms record pass/fail and go on.
// Results: bench/logs/long_chats/<tag>-<arm>.json (+ the engine log, kept) and <tag>.json.
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const ROOT = resolve(import.meta.dir, "..");
const OUT = join(ROOT, "bench", "logs", "long_chats");
function arg(name: string, dflt?: string): string {
  const i = process.argv.indexOf(`--${name}`);
  if (i >= 0 && process.argv[i + 1] !== undefined) return process.argv[i + 1];
  if (dflt !== undefined) return dflt;
  console.error(`long_chats_check: missing --${name}`);
  process.exit(2);
}
const exe = resolve(arg("exe")), tag = arg("tag");
const arms = arg("arms", "live-stagger,live-together,mtp-stagger,b4-stagger").split(",");
mkdirSync(OUT, { recursive: true });

const ARM: Record<string, { chats: number; extra: string[] }> = {
  live: { chats: 3, extra: [] },
  mtp: { chats: 3, extra: ["--batch-mtp"] },
  b4: { chats: 4, extra: [] },
};
const results: Record<string, any> = {};
for (const arm of arms) {
  const [kind, mode] = arm.split("-");
  const a = ARM[kind];
  if (!a || !["stagger", "together"].includes(mode)) { console.error(`long_chats_check: unknown arm ${arm}`); process.exit(2); }
  const out = join(OUT, `${tag}-${arm}.json`);
  const cmd = ["python", "tools/poly_bench.py", "--bin", exe, "--chats", String(a.chats), "--chat-prompt-tokens", "15000",
    "--chat-turns", "3", "--chat-stagger", mode === "stagger" ? "16" : "0", "--prompt-tokens", "14800", "--max-tokens", "128",
    "--solo-after", "--keep-log", "--env", "STRATA_STEP_STATS=1", "--json-out", out, "--label", `${tag}-${arm}`,
    ...a.extra.map((f) => `--extra-arg=${f}`)];
  const t0 = performance.now();
  console.log(`\n##### ${arm}: ${cmd.join(" ")}`);
  const r = spawnSync(cmd[0], cmd.slice(1), { cwd: ROOT, stdio: ["ignore", "pipe", "pipe"], encoding: "utf-8" });
  process.stdout.write(r.stderr ?? "");
  const ok = r.status === 0 && existsSync(out);
  const err = ok ? null : ((r.stderr ?? "").match(/RuntimeError: (ERR[^\n]*)/)?.[1] ?? `exit ${r.status}`);
  const log = (r.stderr ?? "").match(/log=([^)\s]+)/)?.[1] ?? null;
  results[arm] = { ok, err, engine_log: log, s: +((performance.now() - t0) / 1000).toFixed(1),
    ...(ok ? (() => { const d = JSON.parse(readFileSync(out, "utf-8")); const c = d.chats[String(a.chats)];
      return { turn1_tok_s: c.total_tok_s, later_tok_s: (c.later_turns ?? []).map((t: any) => t.total_tok_s),
        last_prompt_tokens: c.last_prompt_tokens, solo_after: d.solo_after?.decode_tps, vram_guard_last: d.vram_guard_last,
        vram_experts_at_load: d.vram_experts_at_load, engine_log: d.log_path }; })() : {}) };
  console.log(`##### ${arm}: ${ok ? "PASS" : "FAIL"} ${JSON.stringify(results[arm])}`);
  writeFileSync(join(OUT, `${tag}.json`), JSON.stringify({ tag, exe, results }, null, 1));
  if (!ok && kind === "live") { console.error(`long_chats_check: today's config lost a conversation (${arm}); stopping`); process.exit(3); }
}
console.log(`\nlong_chats_check ${tag}: ${Object.entries(results).map(([k, v]) => `${k} ${v.ok ? "PASS" : "FAIL"}`).join(", ")}`);
