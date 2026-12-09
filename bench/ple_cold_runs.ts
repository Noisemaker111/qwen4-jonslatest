// Runs bench/ple_cold_fetch.exe (the PLE layer's wait on a cold table, off the card) over ways of fetching, each on fresh
// rows, with the PLE shard out of Windows' file cache: waits until the live gateway holds no chat, unloads its model (the
// engine maps the shard, which keeps it cached), drops the shard, runs, and loads the model again. GPU untouched.
//   bun bench/ple_cold_runs.ts [--modes engine,one,wait,read,nofetch] [--reps 2] [--layer0 150] [--threads 12]
//        [--io 1,2]   (disk priorities to run each mode at: 1 = Low, what the gateway's engine inherits; 2 = Normal)
// Rows: bench/logs/ple_cold/rows-r<N>.bin (bun bench/ple_pages.ts <prompt.ids> --rows ... --remap N; one file a run).
// Writes bench/logs/ple_cold/<time>.json.
import { spawnSync } from "node:child_process";
import { existsSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const ROOT = resolve(import.meta.dir, "..");
const GW = "http://127.0.0.1:11435";
const SHARD2 = join(ROOT, "models/qwen4-obliterated/UD-IQ4_XS-Q8PLE/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00002-of-00002.gguf");
const EXE = join(ROOT, "bench/logs/disk/ple_cold_fetch.exe");
const opt = (f: string, d: string) => { const i = process.argv.indexOf(f); return i > 0 ? process.argv[i + 1] : d; };
const modes = opt("--modes", "engine,one,wait,read").split(","), reps = Number(opt("--reps", "2"));
const ios = opt("--io", "").split(",").filter(Boolean);
const say = (m: string) => console.log(`[ple_cold_runs ${new Date().toLocaleTimeString("en-US", { timeZone: "America/Detroit" })}] ${m}`);
const status = async () => (await (await fetch(`${GW}/admin/status`)).json()) as any;
const until = async (ok: (s: any) => boolean, what: string) => {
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

await until((s) => s.active_requests === 0, "idle moment");
say(`unload: ${(await fetch(`${GW}/admin/unload`, { method: "POST", headers: { "Content-Type": "application/json" }, body: '{"force": true}' })).status}`);
await until((s) => !s.running, "unloaded model");
py(`import psutil, time
t = time.time()
while any((p.info['name'] or '').lower().startswith('strata-poly') for p in psutil.process_iter(['name'])) and time.time() - t < 60: time.sleep(0.2)`);
const runs: any[] = [];
try {
  py(`import sys; sys.path.insert(0,'bench'); from cold_start import drop_from_file_cache; from pathlib import Path; drop_from_file_cache(Path(r'''${SHARD2}'''))`);
  let n = Number(opt("--first-rows", "1"));
  for (let r = 0; r < reps; r++)
    for (const m of modes) for (const io of ios.length ? ios : [""]) {
      const rows = join(ROOT, `bench/logs/ple_cold/rows-r${n++}.bin`);
      if (!existsSync(rows)) throw new Error(`${rows} missing: bun bench/ple_pages.ts <prompt.ids> --rows ${rows} --remap ${n - 1}`);
      const s = await status().catch(() => null);
      if (s?.running) { say(`the gateway loaded a model (a chat came): stopping`); break; }
      const p = spawnSync(EXE, [SHARD2, rows, m, opt("--layer0", "150"), "2048", opt("--threads", "12")], { encoding: "utf-8", env: { ...process.env, ...(io ? { PLE_IO_PRIORITY: io } : {}) } });
      const out = (p.stdout || "") + (p.stderr || "");
      const wait = Number(/layer 1 \(the PLE wait\) (\d+) ms/.exec(out)?.[1]);
      runs.push({ mode: m, io: io || null, rows, wait_ms: wait, out });
      say(`${m}${io ? ` io ${io}` : ""}: PLE wait ${wait} ms\n${out.trim()}`);
    }
} finally {
  const s = await status().catch(() => null);
  if (!s?.running) say(`load: ${(await fetch(`${GW}/admin/load`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model: "qwen4-jonslatest" }) })).status}`);
  const file = join(ROOT, "bench/logs/ple_cold", `${new Date().toISOString().replace(/[-:]/g, "").replace("T", "-").slice(0, 15)}.json`);
  writeFileSync(file, JSON.stringify({ at: new Date().toISOString(), modes, reps, runs }, null, 1));
  say(`wrote ${file}`);
}
