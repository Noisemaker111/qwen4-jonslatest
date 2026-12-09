// Runs a drive bench (or any command) beside per-second Windows counters and says what else was in the path: Windows
// Defender's CPU (MsMpEng), the System process's, the whole disk's read MB/s and reads/s, and the busiest readers.
// For the cold-start question "is Defender scanning the model's page faults and not its large reads?"
// (docs/PERF_FIRST_REASONING.md, cold-file rows).
//   bun bench/disk_sampled.ts --label <name> -- <command...>
// Appends one JSON line per run to bench/logs/disk/sampled.jsonl and prints it.
import { spawn } from "node:child_process";
import { appendFileSync, mkdirSync } from "node:fs";
import { join, resolve } from "node:path";

const ROOT = resolve(import.meta.dir, "..");
const dd = process.argv.indexOf("--");
const li = process.argv.indexOf("--label");
const label = li > 0 && li < dd ? process.argv[li + 1] : "run";
const cmd = process.argv.slice(dd + 1);
if (dd < 0 || !cmd.length) throw new Error("usage: bun bench/disk_sampled.ts --label <name> -- <command...>");

const counters = [
  "\\Process(MsMpEng)\\% Processor Time",
  "\\Process(System)\\% Processor Time",
  "\\PhysicalDisk(_Total)\\Disk Read Bytes/sec",
  "\\PhysicalDisk(_Total)\\Disk Reads/sec",
  "\\PhysicalDisk(_Total)\\Avg. Disk Read Queue Length",
  "\\Process(*)\\IO Read Bytes/sec",
];
const tp = spawn("typeperf", [...counters, "-si", "1"], { stdio: ["ignore", "pipe", "ignore"] });
let head: string[] | null = null;
const rows: number[][] = [];
let buf = "";
tp.stdout!.on("data", (d: Buffer) => {
  buf += d.toString();
  for (let nl; (nl = buf.indexOf("\n")) >= 0; buf = buf.slice(nl + 1)) {
    const line = buf.slice(0, nl).trim();
    if (!line.startsWith('"')) continue;
    const cells = line.slice(1, -1).split('","');
    if (!head) { head = cells; continue; }
    rows.push(cells.slice(1).map((c) => Number(c) || 0));
  }
});
// typeperf's first sample lands about a second after it starts: begin the command once it has a header and a row
await new Promise<void>((ok) => { const t = setInterval(() => { if (rows.length) { clearInterval(t); ok(); } }, 100); });
const before = rows.length;
const t0 = performance.now();
const out = await new Promise<string>((ok) => {
  const p = spawn(cmd[0], cmd.slice(1), { cwd: ROOT, stdio: ["ignore", "pipe", "inherit"] });
  let s = "";
  p.stdout!.on("data", (d: Buffer) => { s += d.toString(); process.stdout.write(d); });
  p.on("exit", () => ok(s));
});
const secs = (performance.now() - t0) / 1000;
await new Promise((r) => setTimeout(r, 1200));   // the last second's sample
tp.kill();
const h = head!.slice(1);
const during = rows.slice(before);
const col = (re: RegExp) => h.findIndex((x) => re.test(x));
const mean = (i: number) => (i < 0 || !during.length ? null : Math.round((during.reduce((a, r) => a + r[i], 0) / during.length) * 10) / 10);
const peak = (i: number) => (i < 0 || !during.length ? null : Math.round(Math.max(...during.map((r) => r[i])) * 10) / 10);
const readers: Record<string, number> = {};
h.forEach((name, i) => {
  const m = name.match(/\\Process\(([^)]+)\)\\IO Read Bytes\/sec/);
  if (m && m[1] !== "_Total" && m[1] !== "Idle") readers[m[1]] = (readers[m[1]] ?? 0) + during.reduce((a, r) => a + r[i], 0) / Math.max(1, during.length);
});
const top = Object.entries(readers).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([n, v]) => `${n} ${(v / 1e6).toFixed(0)} MB/s`);
const rec = {
  at: new Date().toLocaleString("en-US", { timeZone: "America/Detroit" }), label, seconds: Math.round(secs * 10) / 10, samples: during.length,
  msmpeng_cpu_mean: mean(col(/MsMpEng.*Processor/)), msmpeng_cpu_peak: peak(col(/MsMpEng.*Processor/)),
  system_cpu_mean: mean(col(/\(System\).*Processor/)),
  disk_read_mbs_mean: (mean(col(/Disk Read Bytes/)) ?? 0) / 1e6, disk_reads_s_mean: mean(col(/Disk Reads\/sec/)),
  disk_queue_mean: mean(col(/Queue Length/)), top_readers: top,
  result: out.trim().split(/\r?\n/).pop(),
};
mkdirSync(join(ROOT, "bench/logs/disk"), { recursive: true });
appendFileSync(join(ROOT, "bench/logs/disk/sampled.jsonl"), JSON.stringify(rec) + "\n");
console.log(JSON.stringify(rec));
