// The host-memory proof as one lease: the lazy pinned copy (STRATA_POLY_MIRROR=lazy) against latest's binary, warm and
// with the model files out of the file cache, on fast and on smart, plus smart's decode-vs-RAM-bandwidth slope.
//   compute run --need rtx3070 -- bun bench/host_mem_proof.ts --base <34a6698 exe> --new <lazy exe> [--skip smoke,warm,...]
//     [--tag hmp] [--warm-reps 3] [--cold-reps 2] [--new-env K=V | --new-env none]   (the new arm's env, STRATA_POLY_MIRROR=lazy by default; none: the binary alone)
// Steps (each stops the run on failure; logs under bench/logs/host_mem_proof/<stamp>/):
//   smoke  one warm first_tool_probe of the new arm, its engine log checked for the copy's lines
//   warm   bun bench/paired_proof.ts --reps 3 --new-env STRATA_POLY_MIRROR=lazy
//   cold   the same with --cold --reps 2 (files dropped from Windows' file cache before every probe)
//   smart  first_tool_probe base/new on DP-Q6Q8-29G (load, first reasoning, turn 2, free RAM), then follow_ab x2
//   slope  bun bench/ram_slope.ts --models smart --hogs none,mem6,cache6 --reps 2
// The live gateway is unloaded first (refused if a chat is running); it loads latest again by itself after the lease.
import { spawnSync } from "node:child_process";
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const ROOT = resolve(import.meta.dir, "..");
const GW = "http://127.0.0.1:11435";
const DP = "models/qwen4-obliterated/DP-Q6Q8-29G/Qwen4-35B-A3B-OBLITERATED-DP-Q6Q8-29G-00001-of-00002.gguf";
const NEW_ENV = (() => { const i = process.argv.indexOf("--new-env"); const v = i >= 0 ? process.argv[i + 1] : "STRATA_POLY_MIRROR=lazy"; return v === "none" ? "" : v; })();
const LAZY = NEW_ENV;
const envArg = (flag: string) => (LAZY ? [flag, LAZY] : []);
const arg = (n: string, d?: string) => {
  const i = process.argv.indexOf(`--${n}`);
  if (i >= 0 && process.argv[i + 1]) return process.argv[i + 1];
  if (d !== undefined) return d;
  throw new Error(`missing --${n}`);
};
const base = arg("base"), neu = arg("new");
const skip = new Set(arg("skip", "").split(",").filter(Boolean));
const stamp = new Date().toISOString().replace(/[-:]/g, "").slice(0, 15);
const OUT = join(ROOT, "bench/logs/host_mem_proof", stamp);
mkdirSync(OUT, { recursive: true });
const log = (m: string) => console.log(`[host_mem_proof ${new Date().toLocaleTimeString()}] ${m}`);

function run(label: string, cmd: string[]) {
  const t0 = performance.now();
  log(`${label}: ${cmd.join(" ")}`);
  const r = spawnSync(cmd[0], cmd.slice(1), { cwd: ROOT, stdio: "inherit" });
  log(`${label}: exit ${r.status} in ${((performance.now() - t0) / 1000).toFixed(0)} s`);
  if (r.status !== 0) throw new Error(`${label} failed (exit ${r.status})`);
}
async function gw(path: string, body?: object) {
  const r = await fetch(`${GW}${path}`, body ? { method: "POST", body: JSON.stringify(body), headers: { "Content-Type": "application/json" },
                                                  signal: AbortSignal.timeout(60000) } : { signal: AbortSignal.timeout(5000) });
  return { status: r.status, json: await r.json().catch(() => null) as any };
}

const h = (await gw("/health")).json ?? {};
if (h.busy || Number(h.concurrency?.active_requests ?? 0) > 0) throw new Error("the live gateway has a chat running");
log(`gateway before: ${JSON.stringify(h)}`);
if (h.running) log(`unload: ${JSON.stringify(await gw("/admin/unload", {}))}`);
const probe = (tag: string, exe: string, extra: string[]) =>
  run(`probe ${tag}`, ["python", "bench/first_tool_probe.py", "--binary", exe, "--tag", `hmp-${tag}`, "--turns", "2", ...extra]);
try {
  if (!skip.has("smoke")) {
    probe("smoke-new", neu, envArg("--env"));
    const logText = readFileSync(join(ROOT, "bench/logs/first_tool_probe/hmp-smoke-new-engine.log"), "utf-8");
    const lines = logText.split(/\r?\n/).filter((l) => /pinned copy|pinned memory|read \d+ tokens in/.test(l));
    writeFileSync(join(OUT, "smoke_lines.txt"), lines.join("\n"));
    lines.forEach((l) => log(`smoke: ${l.slice(0, 300)}`));
    if (LAZY.includes("lazy") && !lines.some((l) => /filled by the reads/.test(l))) throw new Error("smoke: the engine made no lazy copy (RAM check refused it?)");
  }
  const tag = arg("tag", "hmp");
  if (!skip.has("warm")) run("warm", ["bun", "bench/paired_proof.ts", "--base", base, "--new", neu, "--tag", `${tag}-warm`, "--reps", arg("warm-reps", "3"), ...envArg("--new-env")]);
  if (!skip.has("cold")) run("cold", ["bun", "bench/paired_proof.ts", "--base", base, "--new", neu, "--tag", `${tag}-cold`, "--reps", arg("cold-reps", "2"), ...envArg("--new-env"), "--cold"]);
  if (!skip.has("smart")) {
    const ex = ["--extra", `--model ${resolve(ROOT, DP)} --ram-experts-mib 30720`];
    for (const r of [1, 2]) {
      probe(`smart-base-r${r}`, base, ex);
      probe(`smart-new-r${r}`, neu, [...ex, ...envArg("--env")]);
    }
    run("smart follow", ["python", "bench/follow_ab.py", "--from", "bench/logs/decode_probe/sd-base3-20261206-202209.json", "--turn", "2",
      "--repeat", "2", "--model", DP, "--profile", "tools/qwen4-gateway/obl-iq4.eprof", "--env", "STRATA_DECODE_PROFILE=1",
      "--extra", "--batch 3 --ram-experts-mib 30720", "--arm", `base=${base}`, "--arm", `new=${neu}`, ...(LAZY ? ["--arm-env", `new=${LAZY}`] : [])]);
  }
  if (!skip.has("slope")) run("slope", ["bun", "bench/ram_slope.ts", "--models", "smart", "--hogs", "none,mem6,cache6", "--reps", "2"]);
} finally {
  // Jon's model back on the card: not asked for here, since this runs inside the rtx3070 lease and the gateway
  // refuses a load while the lease holds the card (2026-12-09); engine_guard loads it again by itself once the card
  // has been free 15 s after the lease ends.
  log(`gateway: ${JSON.stringify((await gw("/health").catch(() => ({ json: null }))).json)} (it reloads by itself after the lease)`);
  const files = readdirSync(join(ROOT, "bench/logs/first_tool_probe")).filter((f) => f.startsWith("hmp-"));
  writeFileSync(join(OUT, "probe_files.json"), JSON.stringify(files, null, 1));
  log(`logs: ${OUT}`);
}
