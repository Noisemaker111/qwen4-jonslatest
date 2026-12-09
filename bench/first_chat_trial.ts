// One real OpenCode first chat through the live gateway, as Jon's agents make it (Lead 2026-12-09 05:53: 2 of 2 slow
// after unload, turn 2 of the read = Qwen4's PLE layer 20.4 s): wait until the gateway holds no chat, unload its model,
// optionally drop the PLE shard (model shard 2) from Windows' file cache or read it back, then `opencode run` the chat;
// the gateway starts the engine process-cold and the chat comes at ready. Prints the gateway's chat timings and the
// engine's read lines (read's wall: turn 2 is the PLE layer).
//   bun bench/first_chat_trial.ts [--ple cold|warm|asis] [--experts cold] [--tag T]     (no lease: live inference on the gateway)
// --experts cold: model shard 1 (the experts the engine keeps in RAM, mapped) dropped from the file cache too
// Writes bench/logs/first_chat_trial/<time>-<tag>.json. The gateway is left loaded (the chat loads it).
import { spawnSync } from "node:child_process";
import { mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const ROOT = resolve(import.meta.dir, "..");
const GW = "http://127.0.0.1:11435";
const SHARD2 = join(ROOT, "models/qwen4-obliterated/UD-IQ4_XS-Q8PLE/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00002-of-00002.gguf");
const ENGINE_LOG = join(ROOT, "bench/logs/polystrata-engine.log"), GW_LOG = join(ROOT, "bench/logs/gateway.log");
const ASK = "Read the file AGENTS.md in this folder and tell me, in one sentence, what GPU Jon's PC has";
const opt = (f: string, d: string) => { const i = process.argv.indexOf(f); return i > 0 ? process.argv[i + 1] : d; };
const ple = opt("--ple", "asis"), tag = opt("--tag", ple), expertsCold = opt("--experts", "") === "cold";
const SHARD1 = SHARD2.replace("-00002-of-", "-00001-of-");
const say = (m: string) => console.log(`[first_chat_trial ${new Date().toLocaleTimeString("en-US", { timeZone: "America/Detroit" })}] ${m}`);
const status = async () => (await (await fetch(`${GW}/admin/status`)).json()) as any;
const until = async (ok: (s: any) => boolean, what: string) => {   // the gateway's own state, asked every second
  const t0 = Date.now();
  for (;;) {
    const s = await status().catch(() => null);
    if (s && ok(s)) return s;
    if (Date.now() - t0 > 600_000) throw new Error(`gateway: no ${what} in 10 min`);
    await Bun.sleep(1000);
  }
};
const py = (code: string) => {
  const r = spawnSync("python", ["-c", code], { cwd: ROOT, encoding: "utf-8" });
  if (r.status !== 0) throw new Error(r.stderr);
  return r.stdout.trim();
};
const coldShare = () => py(`import sys,os; sys.path.insert(0,'tools/qwen4-gateway'); import file_warm
p=r'''${SHARD2}'''; c=file_warm.cold_chunks([p]); print(round(100*len(c)/((os.path.getsize(p)+(8<<20)-1)//(8<<20))))`);

await until((s) => s.active_requests === 0, "idle moment");
const u = await fetch(`${GW}/admin/unload`, { method: "POST", headers: { "Content-Type": "application/json" }, body: '{"force": true}' });
say(`unload: ${u.status}`);
await until((s) => !s.running, "unloaded model");
// the engine process gone too: a view still mapping the shard keeps its pages cached
py(`import psutil, time
t = time.time()
while any((p.info['name'] or '').lower().startswith('strata-poly') for p in psutil.process_iter(['name'])) and time.time() - t < 60: time.sleep(0.2)`);
const rec: any = { tag, ple, experts_cold: expertsCold, at: new Date().toISOString() };
if (expertsCold) py(`import sys; sys.path.insert(0,'bench'); from cold_start import drop_from_file_cache; from pathlib import Path; drop_from_file_cache(Path(r'''${SHARD1}'''))`);
if (ple === "cold" || ple === "warm") {   // nothing maps the shard now: NTFS drops its cached pages
  py(`import sys; sys.path.insert(0,'bench'); from cold_start import drop_from_file_cache; from pathlib import Path; drop_from_file_cache(Path(r'''${SHARD2}'''))`);
}
if (ple === "warm") {
  const t0 = performance.now();
  rec.warm = JSON.parse(py(`import sys,json; sys.path.insert(0,'tools/qwen4-gateway'); import file_warm; print(json.dumps(file_warm.warm([r'''${SHARD2}'''], threads=12)))`));
  rec.warm_s = +((performance.now() - t0) / 1000).toFixed(1);
}
rec.ple_cold_pct = +coldShare();
say(`PLE shard ${rec.ple_cold_pct}% out of the file cache before the chat${rec.warm_s ? ` (read back in ${rec.warm_s} s)` : ""}`);
const e0 = statSync(ENGINE_LOG).size, g0 = statSync(GW_LOG).size, t0 = performance.now();
const oc = spawnSync("opencode", ["run", "-m", "ollama/qwen4-jonslatest#xhigh", "--archived", "--auto", "--title", `first_chat_trial ${tag}`, ASK],
  { cwd: ROOT, encoding: "utf-8", timeout: 600_000 });
if (oc.status !== 0) say(`opencode exit ${oc.status}: ${(oc.stderr || oc.stdout || "").slice(-400)}`);
rec.opencode_s = +((performance.now() - t0) / 1000).toFixed(1);
rec.answer = (oc.stdout || "").trim().slice(-300);
const tail = (p: string, from: number) => readFileSync(p).subarray(from).toString("utf-8").split(/\r?\n/);
rec.engine = tail(ENGINE_LOG, e0).filter((l) => /strata-poly: read |read's wall|strata serve: prompt|warm start/.test(l));
rec.chats = tail(GW_LOG, g0).filter((l) => l.includes("chat timings")).map((l) => {
  const j = JSON.parse(l.slice(l.indexOf("{")));
  return { load: j.load, first_reasoning_s: j.first_reasoning_s, first_tool_s: j.first_tool_s, prefill_s: j.prefill_s, new_prompt_tokens: j.new_prompt_tokens, wall_s: j.wall_s };
});
const out = join(ROOT, "bench/logs/first_chat_trial");
mkdirSync(out, { recursive: true });
const file = join(out, `${new Date().toISOString().replace(/[-:]/g, "").replace("T", "-").slice(0, 15)}-${tag}.json`);
writeFileSync(file, JSON.stringify(rec, null, 1));
for (const c of rec.chats) say(`chat: ${JSON.stringify(c)}`);
for (const l of rec.engine) if (/read's wall/.test(l)) say(l.slice(0, 160));
say(`opencode ${rec.opencode_s} s; wrote ${file}`);
const end = await status().catch(() => null);   // Jon's model is never left unloaded
if (!end?.running) say(`load: ${(await fetch(`${GW}/admin/load`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model: "qwen4-jonslatest" }) })).status}`);
