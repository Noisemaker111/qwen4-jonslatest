// How latest's decode moves with RAM bandwidth on this PC, measured: the CPU experts' ms and GB/s a token against
// what is left of the DDR4 bus.  docs/RAM_TUNING.md holds the result and the BIOS settings it prices.
//   compute run --need rtx3070 -- bun bench/ram_slope.ts [--models fast,smart] [--hogs none,mem3,mem6,cache6] [--reps 3]
// Each run is one `bench/follow_ab.py` arm (identical forced tokens: the probe's turn 2, 512 tokens, STRATA_DECODE_PROFILE=1)
// beside `mem_read_bw hog` (bench/mem_read_bw.cpp), which reads RAM on N threads and so takes bandwidth away:
//   none    nothing beside the engine
//   memN    N threads reading a 1 GiB buffer as fast as they can (DRAM)
//   cacheN  N threads reading a 1 MiB buffer (L2, no DRAM): the same cores busy, the control for core sharing
// Model by model (a warm-up run first, not counted), hogs interleaved within each rep.  The engine's own DPROF gives
// the x (GB/s its CPU experts got in their round of products) and the y (CPU-expert ms a token, tok/s); the fit is
// ms_cpu = MB_tok / GBs, checked against the runs, and tok/s at another GB/s = 1000 / (ms_rest + MB_tok / GBs).
// Writes bench/logs/ram_slope/<stamp>.json.
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const ROOT = resolve(import.meta.dir, "..");
const OUT = join(ROOT, "bench/logs/ram_slope");
const HOG = join(OUT, "mem_read_bw.exe");
const PROBE = join(ROOT, "bench/logs/decode_probe/sd-base3-20261206-202209.json");
const EXE = join(ROOT, "research/external/PolyStrata/engine/build/strata-poly.exe");
const DP = join(ROOT, "models/qwen4-obliterated/DP-Q6Q8-29G/Qwen4-35B-A3B-OBLITERATED-DP-Q6Q8-29G-00001-of-00002.gguf");
const MODELS: Record<string, string[]> = {
  fast: ["--extra", "--batch 3"],
  smart: ["--model", DP, "--profile", join(ROOT, "tools/qwen4-gateway/obl-iq4.eprof"),
          "--extra", "--batch 3 --ram-experts-mib 30720"],
};
const HOGS: Record<string, string[] | null> = {
  none: null,
  mem3: ["hog", "1000", "3", "1024", "3600"],
  mem6: ["hog", "1000", "6", "1024", "3600"],
  cache6: ["hog", "1000", "6", "2", "3600"],   // 2 MiB over 6 threads: 341 KiB each, inside a core's 512 KiB L2
};

function arg(name: string, dflt: string): string {
  const i = process.argv.indexOf(name);
  return i > 0 ? process.argv[i + 1] : dflt;
}
const models = arg("--models", "fast,smart").split(",");
const hogs = arg("--hogs", "none,mem3,mem6,cache6").split(",");
const reps = Number(arg("--reps", "3"));
const log = (m: string) => console.log(`[ram_slope ${new Date().toLocaleTimeString()}] ${m}`);

if (!existsSync(HOG)) {
  const b = Bun.spawnSync(["python", join(ROOT, "bench/mem_read_bw.py"), "--build", HOG], { stdout: "inherit", stderr: "inherit" });
  if (b.exitCode !== 0) process.exit(b.exitCode ?? 1);
}

type Hog = { proc: ReturnType<typeof spawn>; seconds: number[] };
function startHog(name: string): Promise<Hog | null> {
  const argv = HOGS[name];
  if (argv === undefined) throw new Error(`unknown hog ${name}`);
  if (!argv) return Promise.resolve(null);
  const proc = spawn(HOG, argv, { stdio: ["ignore", "pipe", "inherit"] });
  const hog: Hog = { proc, seconds: [] };
  return new Promise((ok, fail) => {
    let buf = "";
    proc.stdout!.on("data", (d: Buffer) => {
      buf += d.toString();
      for (let nl; (nl = buf.indexOf("\n")) >= 0; buf = buf.slice(nl + 1)) {
        const m = buf.slice(0, nl).match(/second \d+: ([\d.]+) GB\/s/);
        if (m && hog.seconds.push(Number(m[1])) === 1) ok(hog);   // drawing: the run may start
      }
    });
    proc.on("exit", (code) => { if (!hog.seconds.length) fail(new Error(`hog exited ${code} before its first second`)); });
  });
}
function stopHog(h: Hog | null): number | null {
  if (!h) return null;
  h.proc.kill();
  const s = h.seconds.slice(2);   // the first seconds overlap the engine's load
  return s.length ? Math.round((s.reduce((a, b) => a + b, 0) / s.length) * 10) / 10 : null;
}

async function follow(model: string, tag: string): Promise<any> {
  const argv = ["python", join(ROOT, "bench/follow_ab.py"), "--from", PROBE, "--turn", "2", "--repeat", "1",
                "--env", "STRATA_DECODE_PROFILE=1", ...MODELS[model], "--arm", `${tag}=${EXE}`];
  const proc = Bun.spawn(argv, { cwd: ROOT, stdin: "ignore", stdout: "pipe", stderr: "pipe" });
  const [stdout, stderr] = await Promise.all([new Response(proc.stdout).text(), new Response(proc.stderr).text()]);
  const code = await proc.exited;
  writeFileSync(join(OUT, `${stamp}-${tag}.out`), stdout + "\n--- stderr\n" + stderr);
  if (code !== 0) throw new Error(`follow_ab exited ${code} (${tag}): ${stderr.slice(-1500)}`);
  const line = stdout.split(/\r?\n/).filter((l) => l.startsWith("{")).pop();
  if (!line) throw new Error(`no run line from follow_ab (${tag})`);
  return JSON.parse(line);
}

// The live gateway's engine off the card for these minutes (as tools/poly_bench.py does): refuse if a chat is running.
try {
  const h: any = await (await fetch("http://127.0.0.1:11435/health", { signal: AbortSignal.timeout(3000) })).json();
  if (h.busy || Number(h.concurrency?.active_requests ?? 0) > 0) throw new Error("the live gateway has a chat running");
  if (h.running || h.loaded) {
    const u = await fetch("http://127.0.0.1:11435/admin/unload", { method: "POST", body: "{}",
                          headers: { "Content-Type": "application/json" }, signal: AbortSignal.timeout(30000) });
    log(`gateway unloaded (HTTP ${u.status})`);
  }
} catch (e: any) {
  if (String(e?.message).includes("chat running")) throw e;
  log(`gateway not reachable: ${e?.message}`);
}

mkdirSync(OUT, { recursive: true });
const stamp = new Date().toISOString().replace(/[-:]/g, "").slice(0, 15);
const outPath = join(OUT, `${stamp}.json`);
const plan: [string, string, number][] = [];
for (const m of models) {
  plan.push([m, "none", 0]);   // warm-up: the model's files into the cache, not counted
  for (let r = 1; r <= reps; r++) for (const h of hogs) plan.push([m, h, r]);
}
const rows: any[] = [];
for (const [model, hogName, rep] of plan) {
  const tag = `${model}-${hogName}-${rep}`;
  log(`start ${tag}`);
  const hog = await startHog(hogName);
  let r: any;
  let hogGbs: number | null = null;
  try {
    r = await follow(model, tag);
  } finally {
    hogGbs = stopHog(hog);
  }
  const d = r.dprof ?? {}, c = r.dprof_cpu ?? {};
  const n = d.produced ?? r.generated ?? 1;
  const row = {
    model, hog: hogName, rep, hog_gbs: hogGbs, same_text: r.same_text,
    decode_tps: r.decode_tok_s, prompt_tps: r.prompt_tok_s,
    ms_tok: d.decode_ms ? Math.round((d.decode_ms / n) * 100) / 100 : null,
    cpu_ms_tok: d.cpu_ms ? Math.round((d.cpu_ms / n) * 100) / 100 : null,
    mb_tok: d.cpu_mb ? Math.round(d.cpu_mb / n) : null,
    round_gbs: d.cpu_mb && c.round_ms ? Math.round((d.cpu_mb / c.round_ms) * 10) / 10 : null,
    cpu_gbs: d.cpu_mb && d.cpu_ms ? Math.round((d.cpu_mb / d.cpu_ms) * 10) / 10 : null,
    vram_hit_pct: r.vram_hit_pct, peak_temp_c: r.peak_temp_c,
  };
  rows.push(row);
  log(JSON.stringify(row));
  writeFileSync(outPath, JSON.stringify({ rows }, null, 1));
}

// Per model: medians per hog, then the model of a token's time: rest (card, launches, routing) + MB / GB/s.
const med = (v: number[]) => { const s = [...v].sort((a, b) => a - b); return s.length ? s[Math.floor(s.length / 2)] : NaN; };
const summary: any = {};
for (const model of models) {
  summary[model] = {};
  for (const h of hogs) {
    const rs = rows.filter((r) => r.model === model && r.hog === h && r.rep > 0);
    if (!rs.length) continue;
    const k = (f: string) => med(rs.map((r) => r[f]).filter((x: any) => x != null));
    summary[model][h] = { n: rs.length, decode_tps: k("decode_tps"), ms_tok: k("ms_tok"), cpu_ms_tok: k("cpu_ms_tok"),
                          rest_ms_tok: Math.round((k("ms_tok") - k("cpu_ms_tok")) * 100) / 100, mb_tok: k("mb_tok"),
                          cpu_gbs: k("cpu_gbs"), round_gbs: k("round_gbs"), hog_gbs: k("hog_gbs") };
    log(`${model} ${h}: ${JSON.stringify(summary[model][h])}`);
  }
}
writeFileSync(outPath, JSON.stringify({ rows, summary }, null, 1));
log(`wrote ${outPath}`);
