import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import path from "node:path";
import type { Plugin } from "vite";
import { TIME_RANGE_MS } from "./src/lib/coerce.ts";
import { extractHistoryPoint, normalizeRawGatewayStatus } from "./src/lib/snapshot.ts";
import type { GitCommit, HistoryPoint, TelemetrySnapshot } from "./src/lib/schema.ts";

const GATEWAY_URL = process.env.QWEN4_GATEWAY_URL ?? "http://127.0.0.1:11435";
const REMOTE_API_URL = (process.env.QWEN4_REMOTE_API_URL ?? "").replace(/\/+$/, "");
const REPO_ROOT = path.resolve(import.meta.dirname, "..");
const STATE_MD_PATH = path.join(REPO_ROOT, "STATE.md");
const RESULTS_JSONL_PATH = path.join(REPO_ROOT, "bench", "results.jsonl");
const FACTS_JSON_PATH = path.join(REPO_ROOT, "research", "dashboard_facts.json");
const POLYSTRATA_DIR = path.join(REPO_ROOT, "research", "external", "PolyStrata");

function readChatTimings(limit = 120): Array<Record<string, unknown>> {
  const text = safeReadText(RESULTS_JSONL_PATH);
  if (!text) return [];
  const out: Array<Record<string, unknown>> = [];
  const lines = text.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]?.trim();
    if (!line) continue;
    try {
      const row = JSON.parse(line) as Record<string, unknown>;
      const ct = row["chat_timing"];
      if (typeof ct !== "object" || ct === null || Array.isArray(ct)) continue;
      const rec = ct as Record<string, unknown>;
      const prefillS = typeof rec["prefill_s"] === "number" ? rec["prefill_s"] : null;
      const newToks = typeof rec["new_prompt_tokens"] === "number" ? rec["new_prompt_tokens"] : null;
      const prefillTps =
        prefillS !== null && prefillS > 0 && newToks !== null && newToks > 0
          ? Math.round((newToks / prefillS) * 10) / 10
          : null;
      const atVal = typeof rec["at"] === "number" ? rec["at"] : null;
      out.push({
        n: i,
        model: typeof row["model"] === "string" ? row["model"] : "unknown",
        load: typeof rec["load"] === "string" ? rec["load"] : "unknown",
        outcome: typeof rec["outcome"] === "string" ? rec["outcome"] : "completed",
        error: rec["error"] ?? null,
        http_status: rec["http_status"] ?? null,
        active_chats: rec["active_chats"] ?? null,
        retry_count: rec["retry_count"] ?? null,
        retry_wait_s: rec["retry_wait_s"] ?? null,
        user_perceived_first_reasoning_s: rec["user_perceived_first_reasoning_s"] ?? null,
        user_perceived_wall_s: rec["user_perceived_wall_s"] ?? null,
        reasoning_effort: typeof rec["reasoning_effort"] === "string" ? rec["reasoning_effort"] : null,
        ready_s: rec["ready_s"] ?? null,
        prefill_s: prefillS,
        first_reasoning_s: rec["first_reasoning_s"] ?? null,
        first_answer_or_tool_s: rec["first_answer_or_tool_s"] ?? null,
        wall_s: rec["wall_s"] ?? null,
        prompt_tokens: rec["prompt_tokens"] ?? null,
        new_prompt_tokens: newToks,
        completion_tokens: rec["completion_tokens"] ?? null,
        decode_tps: rec["decode_tps"] ?? null,
        prefill_tps: prefillTps,
        at_ms: atVal !== null ? Math.round(atVal * 1000) : null,
        source_ref: `bench/results.jsonl#L${i + 1}`,
      });
    } catch {
      // skip malformed line
    }
  }
  return out.slice(-limit);
}

function safeReadText(filePath: string): string {
  try {
    return readFileSync(filePath, "utf8");
  } catch {
    return "";
  }
}

function readGitMetadata(): {
  repo: string;
  branches: Array<{ name: string; date: string; subject: string; head: boolean }>;
  commits: GitCommit[];
  dirtyFiles: string[];
  dirtyCount: number;
} {
  const runGit = (args: string[]): string => {
    try {
      return execFileSync("git", ["-C", POLYSTRATA_DIR, ...args], {
        encoding: "utf8",
        timeout: 3000,
        stdio: ["ignore", "pipe", "ignore"],
      });
    } catch {
      return "";
    }
  };

  const branches = runGit([
    "for-each-ref",
    "--sort=-committerdate",
    "--format=%(refname:short)|%(committerdate:iso8601)|%(subject)|%(HEAD)",
    "refs/heads",
  ])
    .split(/\r?\n/)
    .filter((l) => l.includes("|"))
    .map((line) => {
      const [name = "", date = "", subject = "", head = ""] = line.split("|");
      return { name, date, subject, head: head.trim() === "*" };
    });

  const commits = runGit(["log", "-n", "12", "--format=%h|%ci|%an|%s"])
    .split(/\r?\n/)
    .filter((l) => l.includes("|"))
    .map((line) => {
      const [sha = "", date = "", author = "", subject = ""] = line.split("|");
      return { sha, date, author, subject };
    });

  const dirtyFiles = runGit(["status", "--porcelain"])
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);

  return {
    repo: "research/external/PolyStrata",
    branches,
    commits,
    dirtyFiles: dirtyFiles.slice(0, 30),
    dirtyCount: dirtyFiles.length,
  };
}

async function tryProxyRemoteApi(
  reqMethod: string | undefined,
  url: URL,
  res: { statusCode: number; setHeader: (k: string, v: string) => void; end: (body?: string) => void },
): Promise<boolean> {
  if (!REMOTE_API_URL || (reqMethod ?? "GET").toUpperCase() !== "GET") return false;
  try {
    const upstream = await fetch(`${REMOTE_API_URL}${url.pathname}${url.search}`, {
      headers: { Accept: "application/json", "User-Agent": "qwen4-dashboard-preview/1.0" },
      signal: AbortSignal.timeout(8000),
    });
    if (!upstream.ok) return false;
    const text = await upstream.text();
    res.statusCode = upstream.status;
    res.setHeader("Content-Type", "application/json; charset=utf-8");
    res.setHeader("Cache-Control", "no-store");
    res.end(text);
    return true;
  } catch {
    return false;
  }
}

export function devTelemetryPlugin(): Plugin {
  const history: HistoryPoint[] = [];
  let latestOverride: TelemetrySnapshot | null = null;
  let lastHistoryPushMs = 0;

  return {
    name: "qwen4-dev-telemetry",
    configurePreviewServer(server) {
      server.middlewares.use(async (req, res, next) => {
        const url = new URL(req.url ?? "/", "http://127.0.0.1");
        if (!url.pathname.startsWith("/api/")) {
          next();
          return;
        }
        if (await tryProxyRemoteApi(req.method, url, res)) {
          return;
        }
        next();
      });
    },
    configureServer(server) {
      server.middlewares.use(async (req, res, next) => {
        const url = new URL(req.url ?? "/", "http://127.0.0.1");
        if (!url.pathname.startsWith("/api/")) {
          next();
          return;
        }

        if (await tryProxyRemoteApi(req.method, url, res)) {
          return;
        }

        res.setHeader("Content-Type", "application/json; charset=utf-8");
        res.setHeader("Cache-Control", "no-store");

        if (url.pathname === "/api/health") {
          res.end(JSON.stringify({ ok: true, mode: "vite-dev", gatewayUrl: GATEWAY_URL, nowMs: Date.now() }));
          return;
        }

        if (url.pathname === "/api/history") {
          const range = url.searchParams.get("range") ?? "all";
          const now = Date.now();
          const span = TIME_RANGE_MS[range as keyof typeof TIME_RANGE_MS];
          const sinceMs = span ? now - span : 0;
          const pts = history.filter((p) => p.ts >= sinceMs);
          res.end(JSON.stringify({ points: pts, range, totalCount: pts.length, downsampled: false }));
          return;
        }

        if (url.pathname === "/api/inference") {
          const range = url.searchParams.get("range") ?? "all";
          const timings = readChatTimings(2000);
          const now = Date.now();
          const span = TIME_RANGE_MS[range as keyof typeof TIME_RANGE_MS];
          const sinceMs = span ? now - span : 0;
          const allEvents = timings.map((ct) => ({
            id: String(ct["source_ref"] ?? `ct-${ct["n"]}`),
            tsMs: typeof ct["at_ms"] === "number" ? ct["at_ms"] : now,
            modelId: String(ct["model"] ?? "qwen4-jonslatest"),
            source: `gateway-${String(ct["load"] ?? "chat")}`,
            status: typeof ct["outcome"] === "string" ? ct["outcome"] : "completed",
            promptTokens: typeof ct["prompt_tokens"] === "number" ? ct["prompt_tokens"] : null,
            genTokens: typeof ct["completion_tokens"] === "number" ? ct["completion_tokens"] : null,
            loadMs: typeof ct["ready_s"] === "number" ? Math.round(ct["ready_s"] * 1000) : null,
            prefillMs: typeof ct["prefill_s"] === "number" ? Math.round(ct["prefill_s"] * 1000) : null,
            firstReasoningMs: typeof ct["first_reasoning_s"] === "number" ? Math.round(ct["first_reasoning_s"] * 1000) : null,
            firstToolMs: typeof ct["first_answer_or_tool_s"] === "number" ? Math.round(ct["first_answer_or_tool_s"] * 1000) : null,
            decodeMs: null,
            decodeTps: typeof ct["decode_tps"] === "number" ? ct["decode_tps"] : null,
            prefillTps: typeof ct["prefill_tps"] === "number" ? ct["prefill_tps"] : null,
            mtpAccepted: null,
            mtpDrafted: null,
            wallMs: typeof ct["wall_s"] === "number" ? Math.round(ct["wall_s"] * 1000) : null,
            error: typeof ct["error"] === "string" ? ct["error"] : null,
          }));
          const filtered = allEvents.filter((e) => e.tsMs >= sinceMs);
          res.end(
            JSON.stringify({
              events: filtered,
              latest: allEvents[allEvents.length - 1] ?? null,
              range,
              totalCount: filtered.length,
              downsampled: false,
            }),
          );
          return;
        }

        if (url.pathname === "/api/runs") {
          res.end(JSON.stringify({ runs: [], totalCount: 0, range: url.searchParams.get("range") ?? "all" }));
          return;
        }

        if (url.pathname === "/api/snapshot" && req.method === "POST") {
          const chunks: Buffer[] = [];
          for await (const chunk of req) {
            chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
          }
          try {
            const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, unknown>;
            const raw = (body["raw"] ?? body) as Record<string, unknown>;
            latestOverride = normalizeRawGatewayStatus(raw, {
              source: "d1-snapshot",
              receivedAtMs: Date.now(),
              gatewayReachable: true,
              stateMdText: typeof body["stateMd"] === "string" ? body["stateMd"] : safeReadText(STATE_MD_PATH),
              gitOverride: readGitMetadata(),
            });
            history.push(extractHistoryPoint(latestOverride));
            if (history.length > 240) history.shift();
            res.end(JSON.stringify({ ok: true, seq: latestOverride.meta.seq, receivedAtMs: latestOverride.meta.receivedAtMs }));
          } catch (err) {
            res.statusCode = 400;
            res.end(JSON.stringify({ error: err instanceof Error ? err.message : String(err) }));
          }
          return;
        }

        if (url.pathname === "/api/status") {
          const stateMdText = safeReadText(STATE_MD_PATH);
          const gitMeta = readGitMetadata();
          let raw: Record<string, unknown> = {};
          let reachable = false;
          try {
            const upstream = await fetch(`${GATEWAY_URL}/status.json`, {
              signal: AbortSignal.timeout(2500),
            });
            if (upstream.ok) {
              raw = (await upstream.json()) as Record<string, unknown>;
              reachable = true;
            }
          } catch {
            reachable = false;
          }

          if (!reachable && latestOverride) {
            res.end(JSON.stringify(latestOverride));
            return;
          }

          // Ensure facts and chat_timings are always fresh from local files if gateway didn't include them
          const pcObj = (typeof raw["pc"] === "object" && raw["pc"] !== null ? raw["pc"] : {}) as Record<string, unknown>;
          if (!Array.isArray(pcObj["chat_timings"])) {
            const chatTimings = readChatTimings();
            if (chatTimings.length > 0) {
              pcObj["chat_timings"] = chatTimings;
              raw["pc"] = pcObj;
            }
          }
          const proj = (typeof raw["project"] === "object" && raw["project"] !== null ? raw["project"] : {}) as Record<string, unknown>;
          if (!proj["facts"]) {
            try {
              proj["facts"] = JSON.parse(safeReadText(FACTS_JSON_PATH));
              raw["project"] = proj;
            } catch {
              // normalizeFacts falls back to BASELINE_FACTS
            }
          }

          const snap = normalizeRawGatewayStatus(raw, {
            source: reachable ? "live-gateway" : "baseline",
            receivedAtMs: Date.now(),
            gatewayReachable: reachable,
            stateMdText,
            gitOverride: gitMeta,
          });

          const now = Date.now();
          if (now - lastHistoryPushMs >= 4000) {
            history.push(extractHistoryPoint(snap));
            if (history.length > 240) history.shift();
            lastHistoryPushMs = now;
          }

          res.end(JSON.stringify(snap));
          return;
        }

        res.statusCode = 404;
        res.end(JSON.stringify({ error: `Not found: ${url.pathname}` }));
      });
    },
  };
}
