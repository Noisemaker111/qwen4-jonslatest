// Stateless HumanEval batch scorer for compute-pool CPU nodes: runs each task in a disposable --network=none Docker container and cleans up on exit/signal.
import { spawn, spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";

export const DEFAULT_IMAGE = "python:3.12-slim";
export const DEFAULT_TIMEOUT_S = 5.0;
export const DEFAULT_CONCURRENCY = 4;

export interface SandboxTask {
  index: number;
  task_id: string;
  script: string;
  timeout_s?: number;
}

export interface SandboxTaskResult {
  index: number;
  task_id: string;
  passed: boolean;
  eval_error: string | null;
  wall_s: number;
}

export interface ProbeReport {
  ok: boolean;
  sandbox_kind: "compute-docker";
  host: string;
  docker_version: string | null;
  image: string;
  network_mode: "none";
  network_disabled_verified: boolean;
  network_probe_detail: string | null;
  error: string | null;
}

export function buildContainerCmd(containerName: string, taskDir: string, image: string): string[] {
  return [
    "docker",
    "run",
    "--rm",
    "--name",
    containerName,
    "--network",
    "none",
    "--read-only",
    "--cap-drop",
    "ALL",
    "--security-opt",
    "no-new-privileges",
    "--user",
    "65534:65534",
    "--memory",
    "256m",
    "--cpus",
    "1",
    "--pids-limit",
    "64",
    "--tmpfs",
    "/tmp:rw,noexec,nosuid,size=32m",
    "-v",
    `${path.resolve(taskDir)}:/work:ro`,
    "-w",
    "/work",
    image,
    "python",
    "-I",
    "/work/solution.py",
  ];
}

function checkDocker(image: string): { version: string } {
  const info = spawnSync("docker", ["info", "--format", "{{.ServerVersion}}"], {
    encoding: "utf8",
    timeout: 8_000,
  });
  if (info.error || info.status !== 0 || !(info.stdout || "").trim()) {
    throw new Error(`Docker unavailable on ${os.hostname()}: ${(info.stderr || info.error?.message || "no daemon").trim()}`);
  }
  const version = info.stdout.trim().split(/\r?\n/)[0];
  const img = spawnSync("docker", ["image", "inspect", image], {
    encoding: "utf8",
    timeout: 8_000,
  });
  if (img.error || img.status !== 0) {
    throw new Error(`Docker image ${image} missing on ${os.hostname()}: ${(img.stderr || "").trim()}`);
  }
  return { version };
}

function forceRemoveContainer(name: string) {
  try {
    spawnSync("docker", ["rm", "-f", name], { stdio: "ignore", timeout: 5_000 });
  } catch {}
}

function runOneContainer(
  containerName: string,
  taskDir: string,
  image: string,
  timeoutS: number,
  activeContainers: Set<string>,
): Promise<{ code: number; stdout: string; stderr: string; timedOut: boolean; wallS: number }> {
  return new Promise((resolve) => {
    const t0 = performance.now();
    const cmd = buildContainerCmd(containerName, taskDir, image);
    activeContainers.add(containerName);
    const child = spawn(cmd[0], cmd.slice(1), { stdio: ["ignore", "pipe", "pipe"] });
    const outChunks: Buffer[] = [];
    const errChunks: Buffer[] = [];
    let timedOut = false;
    let settled = false;

    const finish = (code: number) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      activeContainers.delete(containerName);
      resolve({
        code,
        stdout: Buffer.concat(outChunks).toString("utf8"),
        stderr: Buffer.concat(errChunks).toString("utf8"),
        timedOut,
        wallS: Number(((performance.now() - t0) / 1000).toFixed(3)),
      });
    };

    const timer = setTimeout(() => {
      timedOut = true;
      forceRemoveContainer(containerName);
      try {
        child.kill("SIGKILL");
      } catch {}
    }, Math.max(250, Math.round(timeoutS * 1000)));

    child.stdout.on("data", (b: Buffer) => outChunks.push(b));
    child.stderr.on("data", (b: Buffer) => errChunks.push(b));
    child.on("error", (err) => {
      errChunks.push(Buffer.from(String(err), "utf8"));
      finish(127);
    });
    child.on("close", (code) => finish(code ?? 1));
  });
}

async function runSingleTask(
  task: SandboxTask,
  workRoot: string,
  image: string,
  defaultTimeoutS: number,
  activeContainers: Set<string>,
): Promise<SandboxTaskResult> {
  const taskDir = path.join(workRoot, `t_${task.index}`);
  const scriptPath = path.join(taskDir, "solution.py");
  const containerName = `q4-he-${process.pid}-${task.index}-${Date.now().toString(36)}`;
  const timeoutS = typeof task.timeout_s === "number" && task.timeout_s > 0 ? task.timeout_s : defaultTimeoutS;

  mkdirSync(taskDir, { recursive: true });
  chmodSync(taskDir, 0o755);
  writeFileSync(scriptPath, task.script, "utf8");
  chmodSync(scriptPath, 0o644);

  try {
    const res = await runOneContainer(containerName, taskDir, image, timeoutS, activeContainers);
    if (res.timedOut) {
      return {
        index: task.index,
        task_id: task.task_id,
        passed: false,
        eval_error: `timeout after ${timeoutS}s`,
        wall_s: res.wallS,
      };
    }
    if (res.code === 0) {
      return {
        index: task.index,
        task_id: task.task_id,
        passed: true,
        eval_error: null,
        wall_s: res.wallS,
      };
    }
    const lines = (res.stderr || res.stdout || "").trim().split(/\r?\n/).filter(Boolean);
    const detail = lines.length ? lines[lines.length - 1].slice(0, 200) : `exit code ${res.code}`;
    return {
      index: task.index,
      task_id: task.task_id,
      passed: false,
      eval_error: detail,
      wall_s: res.wallS,
    };
  } finally {
    rmSync(taskDir, { recursive: true, force: true });
  }
}

const NETWORK_PROBE_SCRIPT = [
  "import socket, sys",
  "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)",
  "s.settimeout(1.5)",
  "try:",
  "    s.connect(('1.1.1.1', 53))",
  "except OSError as exc:",
  "    print(f'REFUSED:{exc}')",
  "    sys.exit(0)",
  "print('CONNECTED_UNEXPECTEDLY')",
  "sys.exit(1)",
  "",
].join("\n");

async function runProbe(image: string, outPath: string): Promise<number> {
  const workRoot = path.join(process.cwd(), `.he_probe_${process.pid}`);
  const activeContainers = new Set<string>();
  const report: ProbeReport = {
    ok: false,
    sandbox_kind: "compute-docker",
    host: os.hostname(),
    docker_version: null,
    image,
    network_mode: "none",
    network_disabled_verified: false,
    network_probe_detail: null,
    error: null,
  };
  try {
    const { version } = checkDocker(image);
    report.docker_version = version;
    mkdirSync(workRoot, { recursive: true });
    chmodSync(workRoot, 0o755);
    const taskDir = path.join(workRoot, "net");
    mkdirSync(taskDir, { recursive: true });
    chmodSync(taskDir, 0o755);
    const scriptPath = path.join(taskDir, "solution.py");
    writeFileSync(scriptPath, NETWORK_PROBE_SCRIPT, "utf8");
    chmodSync(scriptPath, 0o644);
    const cname = `q4-he-probe-${process.pid}`;
    const res = await runOneContainer(cname, taskDir, image, 5.0, activeContainers);
    const out = (res.stdout || res.stderr || "").trim();
    if (res.code === 0 && out.includes("REFUSED:")) {
      report.network_disabled_verified = true;
      report.network_probe_detail = out.slice(0, 200);
      report.ok = true;
    } else {
      report.network_probe_detail = out.slice(0, 200);
      report.error = `network-none verification failed (rc=${res.code}, out=${out.slice(0, 120)})`;
    }
  } catch (err) {
    report.error = (err as Error).message;
  } finally {
    for (const c of activeContainers) forceRemoveContainer(c);
    rmSync(workRoot, { recursive: true, force: true });
  }
  mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify(report, null, 2)}\n`, "utf8");
  console.log(JSON.stringify(report));
  return report.ok ? 0 : 1;
}

async function runBatch(inPath: string, outPath: string, image: string, timeoutS: number, concurrency: number): Promise<number> {
  const t0 = performance.now();
  const { version } = checkDocker(image);
  const raw = JSON.parse(readFileSync(inPath, "utf8"));
  const tasks: SandboxTask[] = Array.isArray(raw) ? raw : raw.tasks;
  if (!Array.isArray(tasks)) throw new Error(`Expected JSON task list in ${inPath}`);

  const workRoot = path.join(process.cwd(), `.he_sandbox_${process.pid}`);
  const activeContainers = new Set<string>();
  let cleaned = false;
  const cleanup = () => {
    if (cleaned) return;
    cleaned = true;
    for (const c of activeContainers) forceRemoveContainer(c);
    try {
      rmSync(workRoot, { recursive: true, force: true });
    } catch {}
  };
  const onSig = () => {
    cleanup();
    process.exit(128);
  };
  process.on("SIGINT", onSig);
  process.on("SIGTERM", onSig);
  process.on("SIGHUP", onSig);

  const results: SandboxTaskResult[] = new Array(tasks.length);
  try {
    mkdirSync(workRoot, { recursive: true });
    chmodSync(workRoot, 0o755);
    let cursor = 0;
    const workers = Math.max(1, Math.min(concurrency, tasks.length || 1));
    await Promise.all(
      Array.from({ length: workers }, async () => {
        while (true) {
          const i = cursor++;
          if (i >= tasks.length) return;
          results[i] = await runSingleTask(tasks[i], workRoot, image, timeoutS, activeContainers);
        }
      }),
    );
  } finally {
    cleanup();
    process.off("SIGINT", onSig);
    process.off("SIGTERM", onSig);
    process.off("SIGHUP", onSig);
  }

  const payload = {
    sandbox_kind: "compute-docker",
    host: os.hostname(),
    docker_version: version,
    image,
    network_mode: "none",
    wall_s: Number(((performance.now() - t0) / 1000).toFixed(3)),
    work_dir_removed: !existsSync(workRoot),
    results,
  };
  mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify(payload, null, 2)}\n`, "utf8");
  const passed = results.filter((r) => r.passed).length;
  console.log(`[humaneval_sandbox] ${passed}/${results.length} passed on ${os.hostname()} (docker ${version}, --network none) in ${payload.wall_s}s`);
  return 0;
}

if (import.meta.main) {
  const argv = process.argv.slice(2);
  let probe = false;
  let inPath = "";
  let outPath = "results.json";
  let image = DEFAULT_IMAGE;
  let timeoutS = DEFAULT_TIMEOUT_S;
  let concurrency = DEFAULT_CONCURRENCY;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--probe") probe = true;
    else if (a === "--in") inPath = argv[++i];
    else if (a === "--out") outPath = argv[++i];
    else if (a === "--image") image = argv[++i];
    else if (a === "--timeout") timeoutS = Number(argv[++i]);
    else if (a === "--concurrency") concurrency = Number(argv[++i]);
    else if (a === "-h" || a === "--help") {
      console.log(
        "Usage: bun humaneval_sandbox.ts --probe --out probe.json [--image python:3.12-slim]\n" +
          "       bun humaneval_sandbox.ts --in tasks.json --out results.json [--image python:3.12-slim] [--timeout 5] [--concurrency 4]",
      );
      process.exit(0);
    } else {
      throw new Error(`Unknown flag: ${a}`);
    }
  }

  const rc = probe ? await runProbe(image, outPath) : await runBatch(inPath, outPath, image, timeoutS, concurrency);
  process.exit(rc);
}
