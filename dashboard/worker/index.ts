import { Effect, Schema } from "effect";
import { asNullStr, asNum, asRec, asStr, normalizeEpochMs, TIME_RANGE_MS } from "../src/lib/coerce";
import { createBaselineSnapshot, extractHistoryPoint, normalizeRawGatewayStatus } from "../src/lib/snapshot";
import {
  AgentRunSchema,
  HistoryPointSchema,
  InferenceEventSchema,
  IngestPayloadSchema,
  TelemetrySnapshotSchema,
  type AgentRun,
  type HistoryPoint,
  type InferenceEvent,
  type TelemetrySnapshot,
  type TimeRange,
} from "../src/lib/schema";

export interface Env {
  DB: D1Database;
  ASSETS: Fetcher;
  INGEST_TOKEN?: string;
}

class HttpError extends Schema.TaggedError<HttpError>()("HttpError", {
  status: Schema.Number,
  message: Schema.String,
}) {}

const JSON_HEADERS = {
  "content-type": "application/json; charset=utf-8",
  "cache-control": "no-store",
};

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: JSON_HEADERS });
}

function parseTimeRange(raw: string | null, fallback: TimeRange = "all"): TimeRange {
  if (!raw) return fallback;
  const low = raw.trim().toLowerCase();
  if (low === "1h" || low === "6h" || low === "24h" || low === "7d" || low === "all") {
    return low;
  }
  return fallback;
}

function rangeSinceMs(range: TimeRange, nowMs = Date.now()): number {
  if (range === "all") return 0;
  return Math.max(0, nowMs - TIME_RANGE_MS[range]);
}

function clampInt(raw: string | null, fallback: number, min: number, max: number): number {
  if (raw === null) return fallback;
  const n = Number(raw);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(Math.max(Math.floor(n), min), max);
}

function asInt(v: unknown): number | null {
  const n = asNum(v);
  return n === null ? null : Math.round(n);
}

function timingSafeEqual(a: string, b: string): boolean {
  const enc = new TextEncoder();
  const ab = enc.encode(a);
  const bb = enc.encode(b);
  if (ab.length !== bb.length) return false;
  let diff = 0;
  for (let i = 0; i < ab.length; i++) {
    diff |= (ab[i] ?? 0) ^ (bb[i] ?? 0);
  }
  return diff === 0;
}

export function authorizeIngest(request: Request, env: Env): Effect.Effect<void, HttpError> {
  const expected = env.INGEST_TOKEN?.trim() ?? "";
  if (!expected) {
    return Effect.fail(new HttpError({ status: 503, message: "Ingest authentication is not configured" }));
  }
  const authHeader = request.headers.get("authorization") ?? "";
  const token = authHeader.startsWith("Bearer ") ? authHeader.slice(7).trim() : "";
  if (!token || !timingSafeEqual(token, expected)) {
    return Effect.fail(new HttpError({ status: 401, message: "Invalid or missing bearer token" }));
  }
  return Effect.void;
}

function readLatestSnapshot(db: D1Database): Effect.Effect<TelemetrySnapshot, HttpError> {
  return Effect.tryPromise({
    try: async () => {
      const row = await db
        .prepare("SELECT seq, source, received_at, payload_json FROM telemetry_latest WHERE id = 1")
        .first<{ seq: number; source: string; received_at: number; payload_json: string }>();
      if (!row) {
        return createBaselineSnapshot(Date.now());
      }
      const parsed = JSON.parse(row.payload_json) as unknown;
      const decoded = Schema.decodeUnknownSync(TelemetrySnapshotSchema)(parsed);
      return {
        ...decoded,
        meta: {
          ...decoded.meta,
          source: "d1-snapshot" as const,
          seq: row.seq,
          receivedAtMs: row.received_at,
        },
      };
    },
    catch: (cause) =>
      new HttpError({
        status: 503,
        message: `Failed to load snapshot from D1: ${cause instanceof Error ? cause.message : String(cause)}`,
      }),
  });
}

interface RawHistoryRow {
  ts: number;
  gpu_util: number | null;
  gpu_vram_mib: number | null;
  gpu_temp_c: number | null;
  gpu_power_w: number | null;
  ram_used_gb: number | null;
  colab_cu: number | null;
  colab_rate: number | null;
  vps_load_1m: number | null;
  vps_disk_free_gb: number | null;
  latest_decode_tps: number | null;
}

function decodeHistoryRows(rows: readonly RawHistoryRow[]): readonly HistoryPoint[] {
  return rows.map((r) =>
    Schema.decodeUnknownSync(HistoryPointSchema)({
      ts: r.ts,
      gpuUtil: r.gpu_util,
      gpuVramMib: r.gpu_vram_mib,
      gpuTempC: r.gpu_temp_c,
      gpuPowerW: r.gpu_power_w,
      ramUsedGb: r.ram_used_gb,
      colabCu: r.colab_cu,
      colabRate: r.colab_rate,
      vpsLoad1m: r.vps_load_1m,
      vpsDiskFreeGb: r.vps_disk_free_gb,
      latestDecodeTps: r.latest_decode_tps,
    }),
  );
}

function readHistory(
  db: D1Database,
  range: TimeRange,
  maxPoints: number,
): Effect.Effect<
  { points: readonly HistoryPoint[]; range: TimeRange; totalCount: number; downsampled: boolean },
  HttpError
> {
  const safeMax = Math.min(Math.max(maxPoints, 20), 1000);
  const sinceMs = rangeSinceMs(range);
  return Effect.tryPromise({
    try: async () => {
      const stats = await db
        .prepare("SELECT COUNT(*) AS cnt, MIN(ts) AS min_ts, MAX(ts) AS max_ts FROM telemetry_history WHERE ts >= ?")
        .bind(sinceMs)
        .first<{ cnt: number; min_ts: number | null; max_ts: number | null }>();

      const totalCount = Number(stats?.cnt ?? 0);
      if (totalCount === 0) {
        return { points: [], range, totalCount: 0, downsampled: false };
      }

      if (totalCount <= safeMax || stats?.min_ts == null || stats?.max_ts == null || stats.max_ts <= stats.min_ts) {
        const result = await db
          .prepare(
            `SELECT ts, gpu_util, gpu_vram_mib, gpu_temp_c, gpu_power_w,
                    ram_used_gb, colab_cu, colab_rate, vps_load_1m, vps_disk_free_gb, latest_decode_tps
             FROM telemetry_history
             WHERE ts >= ?
             ORDER BY ts ASC
             LIMIT ?`,
          )
          .bind(sinceMs, safeMax)
          .all<RawHistoryRow>();
        return {
          points: decodeHistoryRows(result.results ?? []),
          range,
          totalCount,
          downsampled: false,
        };
      }

      const bucketMs = Math.max(1000, Math.ceil((stats.max_ts - stats.min_ts + 1) / safeMax));
      const result = await db
        .prepare(
          `SELECT
             CAST(AVG(ts) AS INTEGER) AS ts,
             ROUND(AVG(gpu_util), 1) AS gpu_util,
             ROUND(AVG(gpu_vram_mib), 0) AS gpu_vram_mib,
             ROUND(AVG(gpu_temp_c), 1) AS gpu_temp_c,
             ROUND(AVG(gpu_power_w), 1) AS gpu_power_w,
             ROUND(AVG(ram_used_gb), 2) AS ram_used_gb,
             ROUND(AVG(colab_cu), 2) AS colab_cu,
             ROUND(AVG(colab_rate), 2) AS colab_rate,
             ROUND(AVG(vps_load_1m), 2) AS vps_load_1m,
             ROUND(AVG(vps_disk_free_gb), 1) AS vps_disk_free_gb,
             ROUND(AVG(latest_decode_tps), 1) AS latest_decode_tps
           FROM telemetry_history
           WHERE ts >= ?
           GROUP BY CAST((ts - ?) / ? AS INTEGER)
           ORDER BY ts ASC`,
        )
        .bind(sinceMs, stats.min_ts, bucketMs)
        .all<RawHistoryRow>();

      return {
        points: decodeHistoryRows(result.results ?? []),
        range,
        totalCount,
        downsampled: true,
      };
    },
    catch: (cause) =>
      new HttpError({
        status: 503,
        message: `Failed to read telemetry history: ${cause instanceof Error ? cause.message : String(cause)}`,
      }),
  });
}

function storeSnapshot(
  db: D1Database,
  request: Request,
): Effect.Effect<{ ok: true; seq: number; receivedAtMs: number }, HttpError> {
  return Effect.gen(function* () {
    const rawBody = yield* Effect.tryPromise({
      try: () => request.json(),
      catch: () => new HttpError({ status: 400, message: "Request body must be valid JSON" }),
    });

    const parsed = yield* Effect.try({
      try: () => Schema.decodeUnknownSync(IngestPayloadSchema)(rawBody),
      catch: () => new HttpError({ status: 400, message: "Payload does not match IngestPayloadSchema" }),
    });

    const nowMs = parsed.pushedAtMs ?? Date.now();
    let snapshot: TelemetrySnapshot;
    if (parsed.snapshot) {
      snapshot = {
        ...parsed.snapshot,
        meta: {
          ...parsed.snapshot.meta,
          source: "d1-snapshot",
          receivedAtMs: nowMs,
        },
      };
    } else if (parsed.raw) {
      snapshot = normalizeRawGatewayStatus(parsed.raw, {
        source: "d1-snapshot",
        receivedAtMs: nowMs,
        gatewayReachable: true,
        ...(parsed.stateMd ? { stateMdText: parsed.stateMd } : {}),
      });
    } else {
      return yield* Effect.fail(new HttpError({ status: 400, message: "Provide either 'snapshot' or 'raw'" }));
    }

    const pt = extractHistoryPoint(snapshot);
    const seq = snapshot.meta.seq > 0 ? snapshot.meta.seq : Math.floor(nowMs / 1000);
    const source = parsed.source ?? "push_status.py";
    const serialized = JSON.stringify({ ...snapshot, meta: { ...snapshot.meta, seq, receivedAtMs: nowMs } });

    yield* Effect.tryPromise({
      try: async () => {
        await db.batch([
          db
            .prepare(
              `INSERT INTO telemetry_latest (id, seq, source, received_at, payload_json)
               VALUES (1, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET
                 seq = excluded.seq,
                 source = excluded.source,
                 received_at = excluded.received_at,
                 payload_json = excluded.payload_json`,
            )
            .bind(seq, source, nowMs, serialized),
          db
            .prepare(
              `INSERT INTO telemetry_history (
                 ts, gpu_util, gpu_vram_mib, gpu_temp_c, gpu_power_w,
                 ram_used_gb, colab_cu, colab_rate, vps_load_1m, vps_disk_free_gb, latest_decode_tps
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
            )
            .bind(
              pt.ts,
              pt.gpuUtil,
              pt.gpuVramMib,
              pt.gpuTempC,
              pt.gpuPowerW,
              pt.ramUsedGb,
              pt.colabCu,
              pt.colabRate,
              pt.vpsLoad1m,
              pt.vpsDiskFreeGb,
              pt.latestDecodeTps,
            ),
        ]);
      },
      catch: (cause) =>
        new HttpError({
          status: 503,
          message: `Failed to store snapshot in D1: ${cause instanceof Error ? cause.message : String(cause)}`,
        }),
    });

    return { ok: true as const, seq, receivedAtMs: nowMs };
  });
}

interface RawInferenceRow {
  id: string;
  ts_ms: number;
  model_id: string;
  source: string;
  status: string;
  prompt_tokens: number | null;
  gen_tokens: number | null;
  load_ms: number | null;
  prefill_ms: number | null;
  first_reasoning_ms: number | null;
  first_tool_ms: number | null;
  decode_ms: number | null;
  decode_tps: number | null;
  prefill_tps: number | null;
  mtp_accepted: number | null;
  mtp_drafted: number | null;
  wall_ms: number | null;
  error: string | null;
}

function decodeInferenceRow(r: RawInferenceRow): InferenceEvent {
  return Schema.decodeUnknownSync(InferenceEventSchema)({
    id: r.id,
    tsMs: r.ts_ms,
    modelId: r.model_id,
    source: r.source,
    status: r.status,
    promptTokens: r.prompt_tokens,
    genTokens: r.gen_tokens,
    loadMs: r.load_ms,
    prefillMs: r.prefill_ms,
    firstReasoningMs: r.first_reasoning_ms,
    firstToolMs: r.first_tool_ms,
    decodeMs: r.decode_ms,
    decodeTps: r.decode_tps,
    prefillTps: r.prefill_tps,
    mtpAccepted: r.mtp_accepted,
    mtpDrafted: r.mtp_drafted,
    wallMs: r.wall_ms,
    error: r.error,
  });
}

function normalizeIncomingInference(raw: unknown, idx: number, nowMs: number): RawInferenceRow | null {
  const r = asRec(raw);
  const modelId = asStr(r["model_id"] ?? r["modelId"] ?? r["model"]);
  if (!modelId) return null;
  const tsMs = normalizeEpochMs(r["ts_ms"] ?? r["tsMs"] ?? r["ts"] ?? r["at_ms"] ?? r["at"]) ?? nowMs;
  const id =
    asNullStr(r["id"]) ?? `inf-${tsMs}-${idx}-${crypto.randomUUID().slice(0, 8)}`;

  return {
    id,
    ts_ms: tsMs,
    model_id: modelId,
    source: asStr(r["source"], "gateway"),
    status: asStr(r["status"], "completed"),
    prompt_tokens: asInt(r["prompt_tokens"] ?? r["promptTokens"]),
    gen_tokens: asInt(r["gen_tokens"] ?? r["genTokens"] ?? r["completion_tokens"]),
    load_ms: asNum(r["load_ms"] ?? r["loadMs"]),
    prefill_ms: asNum(r["prefill_ms"] ?? r["prefillMs"]),
    first_reasoning_ms: asNum(r["first_reasoning_ms"] ?? r["firstReasoningMs"]),
    first_tool_ms: asNum(r["first_tool_ms"] ?? r["firstToolMs"]),
    decode_ms: asNum(r["decode_ms"] ?? r["decodeMs"]),
    decode_tps: asNum(r["decode_tps"] ?? r["decodeTps"]),
    prefill_tps: asNum(r["prefill_tps"] ?? r["prefillTps"]),
    mtp_accepted: asInt(r["mtp_accepted"] ?? r["mtpAccepted"]),
    mtp_drafted: asInt(r["mtp_drafted"] ?? r["mtpDrafted"]),
    wall_ms: asNum(r["wall_ms"] ?? r["wallMs"]),
    error: asNullStr(r["error"]),
  };
}

function storeInferenceEvents(
  db: D1Database,
  request: Request,
): Effect.Effect<{ ok: true; count: number }, HttpError> {
  return Effect.gen(function* () {
    const rawBody = yield* Effect.tryPromise({
      try: () => request.json(),
      catch: () => new HttpError({ status: 400, message: "Request body must be valid JSON" }),
    });

    let rawList: unknown[];
    if (Array.isArray(rawBody)) {
      rawList = rawBody;
    } else {
      const obj = asRec(rawBody);
      if (Array.isArray(obj["events"])) {
        rawList = obj["events"];
      } else if (Object.keys(obj).length > 0) {
        rawList = [obj];
      } else {
        rawList = [];
      }
    }

    const nowMs = Date.now();
    const rows = rawList
      .map((item, idx) => normalizeIncomingInference(item, idx, nowMs))
      .filter((x): x is RawInferenceRow => x !== null);

    if (rows.length === 0) {
      return yield* Effect.fail(
        new HttpError({ status: 400, message: "Provide at least one inference event with 'model_id'" }),
      );
    }

    const sql = `INSERT INTO inference_events (
      id, ts_ms, model_id, source, status, prompt_tokens, gen_tokens,
      load_ms, prefill_ms, first_reasoning_ms, first_tool_ms, decode_ms,
      decode_tps, prefill_tps, mtp_accepted, mtp_drafted, wall_ms, error
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(id) DO UPDATE SET
      ts_ms = excluded.ts_ms,
      model_id = excluded.model_id,
      source = excluded.source,
      status = excluded.status,
      prompt_tokens = excluded.prompt_tokens,
      gen_tokens = excluded.gen_tokens,
      load_ms = excluded.load_ms,
      prefill_ms = excluded.prefill_ms,
      first_reasoning_ms = excluded.first_reasoning_ms,
      first_tool_ms = excluded.first_tool_ms,
      decode_ms = excluded.decode_ms,
      decode_tps = excluded.decode_tps,
      prefill_tps = excluded.prefill_tps,
      mtp_accepted = excluded.mtp_accepted,
      mtp_drafted = excluded.mtp_drafted,
      wall_ms = excluded.wall_ms,
      error = excluded.error`;

    yield* Effect.tryPromise({
      try: async () => {
        for (let i = 0; i < rows.length; i += 50) {
          const chunk = rows.slice(i, i + 50);
          await db.batch(
            chunk.map((r) =>
              db
                .prepare(sql)
                .bind(
                  r.id,
                  r.ts_ms,
                  r.model_id,
                  r.source,
                  r.status,
                  r.prompt_tokens,
                  r.gen_tokens,
                  r.load_ms,
                  r.prefill_ms,
                  r.first_reasoning_ms,
                  r.first_tool_ms,
                  r.decode_ms,
                  r.decode_tps,
                  r.prefill_tps,
                  r.mtp_accepted,
                  r.mtp_drafted,
                  r.wall_ms,
                  r.error,
                ),
            ),
          );
        }
      },
      catch: (cause) =>
        new HttpError({
          status: 503,
          message: `Failed to store inference events in D1: ${cause instanceof Error ? cause.message : String(cause)}`,
        }),
    });

    return { ok: true as const, count: rows.length };
  });
}

function readInferenceEvents(
  db: D1Database,
  range: TimeRange,
  maxPoints: number,
  filters: { model?: string | null; source?: string | null },
): Effect.Effect<
  {
    events: readonly InferenceEvent[];
    latest: InferenceEvent | null;
    range: TimeRange;
    totalCount: number;
    downsampled: boolean;
  },
  HttpError
> {
  const safeMax = Math.min(Math.max(maxPoints, 20), 2000);
  const sinceMs = rangeSinceMs(range);
  const whereClauses = ["ts_ms >= ?"];
  const params: unknown[] = [sinceMs];
  if (filters.model) {
    whereClauses.push("model_id = ?");
    params.push(filters.model);
  }
  if (filters.source) {
    whereClauses.push("source = ?");
    params.push(filters.source);
  }
  const whereSql = whereClauses.join(" AND ");

  return Effect.tryPromise({
    try: async () => {
      const [stats, latestRow] = await Promise.all([
        db
          .prepare(`SELECT COUNT(*) AS cnt, MIN(ts_ms) AS min_ts, MAX(ts_ms) AS max_ts FROM inference_events WHERE ${whereSql}`)
          .bind(...params)
          .first<{ cnt: number; min_ts: number | null; max_ts: number | null }>(),
        db
          .prepare(
            `SELECT id, ts_ms, model_id, source, status, prompt_tokens, gen_tokens,
                    load_ms, prefill_ms, first_reasoning_ms, first_tool_ms, decode_ms,
                    decode_tps, prefill_tps, mtp_accepted, mtp_drafted, wall_ms, error
             FROM inference_events
             ORDER BY ts_ms DESC
             LIMIT 1`,
          )
          .first<RawInferenceRow>(),
      ]);

      const latest = latestRow ? decodeInferenceRow(latestRow) : null;
      const totalCount = Number(stats?.cnt ?? 0);
      if (totalCount === 0) {
        return { events: [], latest, range, totalCount: 0, downsampled: false };
      }

      if (totalCount <= safeMax || stats?.min_ts == null || stats?.max_ts == null || stats.max_ts <= stats.min_ts) {
        const result = await db
          .prepare(
            `SELECT id, ts_ms, model_id, source, status, prompt_tokens, gen_tokens,
                    load_ms, prefill_ms, first_reasoning_ms, first_tool_ms, decode_ms,
                    decode_tps, prefill_tps, mtp_accepted, mtp_drafted, wall_ms, error
             FROM inference_events
             WHERE ${whereSql}
             ORDER BY ts_ms ASC
             LIMIT ?`,
          )
          .bind(...params, safeMax)
          .all<RawInferenceRow>();
        return {
          events: (result.results ?? []).map(decodeInferenceRow),
          latest,
          range,
          totalCount,
          downsampled: false,
        };
      }

      const bucketMs = Math.max(1000, Math.ceil((stats.max_ts - stats.min_ts + 1) / safeMax));
      const result = await db
        .prepare(
          `SELECT
             'bucket-' || CAST((ts_ms - ?) / ? AS INTEGER) AS id,
             CAST(AVG(ts_ms) AS INTEGER) AS ts_ms,
             MAX(model_id) AS model_id,
             MAX(source) AS source,
             MAX(status) AS status,
             CAST(AVG(prompt_tokens) AS INTEGER) AS prompt_tokens,
             CAST(AVG(gen_tokens) AS INTEGER) AS gen_tokens,
             ROUND(AVG(load_ms), 1) AS load_ms,
             ROUND(AVG(prefill_ms), 1) AS prefill_ms,
             ROUND(AVG(first_reasoning_ms), 1) AS first_reasoning_ms,
             ROUND(AVG(first_tool_ms), 1) AS first_tool_ms,
             ROUND(AVG(decode_ms), 1) AS decode_ms,
             ROUND(AVG(decode_tps), 2) AS decode_tps,
             ROUND(AVG(prefill_tps), 1) AS prefill_tps,
             SUM(mtp_accepted) AS mtp_accepted,
             SUM(mtp_drafted) AS mtp_drafted,
             ROUND(AVG(wall_ms), 1) AS wall_ms,
             MAX(error) AS error
           FROM inference_events
           WHERE ${whereSql}
           GROUP BY CAST((ts_ms - ?) / ? AS INTEGER)
           ORDER BY ts_ms ASC`,
        )
        .bind(stats.min_ts, bucketMs, ...params, stats.min_ts, bucketMs)
        .all<RawInferenceRow>();

      return {
        events: (result.results ?? []).map(decodeInferenceRow),
        latest,
        range,
        totalCount,
        downsampled: true,
      };
    },
    catch: (cause) =>
      new HttpError({
        status: 503,
        message: `Failed to read inference events: ${cause instanceof Error ? cause.message : String(cause)}`,
      }),
  });
}

interface RawAgentRunRow {
  run_id: string;
  ts_ms: number;
  host: string;
  kind: string;
  model_id: string | null;
  stage: string | null;
  status: string;
  score_pct: number | null;
  kld_mean: number | null;
  same_top_p: number | null;
  decode_tps: number | null;
  prefill_tps: number | null;
  cu_used: number | null;
  artifact_path: string | null;
  artifact_sha256: string | null;
  notes: string | null;
  payload_json: string | null;
}

function decodeAgentRunRow(r: RawAgentRunRow): AgentRun {
  return Schema.decodeUnknownSync(AgentRunSchema)({
    runId: r.run_id,
    tsMs: r.ts_ms,
    host: r.host,
    kind: r.kind,
    modelId: r.model_id,
    stage: r.stage,
    status: r.status,
    scorePct: r.score_pct,
    kldMean: r.kld_mean,
    sameTopP: r.same_top_p,
    decodeTps: r.decode_tps,
    prefillTps: r.prefill_tps,
    cuUsed: r.cu_used,
    artifactPath: r.artifact_path,
    artifactSha256: r.artifact_sha256,
    notes: r.notes,
    payloadJson: r.payload_json,
  });
}

function normalizeIncomingRun(raw: unknown, idx: number, nowMs: number): RawAgentRunRow | null {
  const r = asRec(raw);
  if (Object.keys(r).length === 0) return null;
  const tsMs = normalizeEpochMs(r["ts_ms"] ?? r["tsMs"] ?? r["ts"]) ?? nowMs;
  const runId =
    asNullStr(r["run_id"] ?? r["runId"] ?? r["id"]) ?? `run-${tsMs}-${idx}-${crypto.randomUUID().slice(0, 8)}`;
  const payloadVal = r["payload_json"] ?? r["payloadJson"] ?? r["payload"];
  const payloadJson =
    typeof payloadVal === "string"
      ? payloadVal
      : payloadVal !== undefined && payloadVal !== null
        ? JSON.stringify(payloadVal)
        : null;

  return {
    run_id: runId,
    ts_ms: tsMs,
    host: asStr(r["host"], "pc"),
    kind: asStr(r["kind"], "bench"),
    model_id: asNullStr(r["model_id"] ?? r["modelId"] ?? r["model"]),
    stage: asNullStr(r["stage"] ?? r["label"]),
    status: asStr(r["status"], "completed"),
    score_pct: asNum(r["score_pct"] ?? r["scorePct"]),
    kld_mean: asNum(r["kld_mean"] ?? r["kldMean"] ?? r["kld"]),
    same_top_p: asNum(r["same_top_p"] ?? r["sameTopP"]),
    decode_tps: asNum(r["decode_tps"] ?? r["decodeTps"]),
    prefill_tps: asNum(r["prefill_tps"] ?? r["prefillTps"]),
    cu_used: asNum(r["cu_used"] ?? r["cuUsed"]),
    artifact_path: asNullStr(r["artifact_path"] ?? r["artifactPath"]),
    artifact_sha256: asNullStr(r["artifact_sha256"] ?? r["artifactSha256"]),
    notes: asNullStr(r["notes"]),
    payload_json: payloadJson,
  };
}

function storeAgentRuns(
  db: D1Database,
  request: Request,
): Effect.Effect<{ ok: true; count: number }, HttpError> {
  return Effect.gen(function* () {
    const rawBody = yield* Effect.tryPromise({
      try: () => request.json(),
      catch: () => new HttpError({ status: 400, message: "Request body must be valid JSON" }),
    });

    let rawList: unknown[];
    if (Array.isArray(rawBody)) {
      rawList = rawBody;
    } else {
      const obj = asRec(rawBody);
      if (Array.isArray(obj["runs"])) {
        rawList = obj["runs"];
      } else if (Object.keys(obj).length > 0) {
        rawList = [obj];
      } else {
        rawList = [];
      }
    }

    const nowMs = Date.now();
    const rows = rawList
      .map((item, idx) => normalizeIncomingRun(item, idx, nowMs))
      .filter((x): x is RawAgentRunRow => x !== null);

    if (rows.length === 0) {
      return yield* Effect.fail(new HttpError({ status: 400, message: "Provide at least one run object" }));
    }

    const sql = `INSERT INTO agent_runs (
      run_id, ts_ms, host, kind, model_id, stage, status,
      score_pct, kld_mean, same_top_p, decode_tps, prefill_tps,
      cu_used, artifact_path, artifact_sha256, notes, payload_json
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(run_id) DO UPDATE SET
      ts_ms = excluded.ts_ms,
      host = excluded.host,
      kind = excluded.kind,
      model_id = excluded.model_id,
      stage = excluded.stage,
      status = excluded.status,
      score_pct = excluded.score_pct,
      kld_mean = excluded.kld_mean,
      same_top_p = excluded.same_top_p,
      decode_tps = excluded.decode_tps,
      prefill_tps = excluded.prefill_tps,
      cu_used = excluded.cu_used,
      artifact_path = excluded.artifact_path,
      artifact_sha256 = excluded.artifact_sha256,
      notes = excluded.notes,
      payload_json = excluded.payload_json`;

    yield* Effect.tryPromise({
      try: async () => {
        for (let i = 0; i < rows.length; i += 50) {
          const chunk = rows.slice(i, i + 50);
          await db.batch(
            chunk.map((r) =>
              db
                .prepare(sql)
                .bind(
                  r.run_id,
                  r.ts_ms,
                  r.host,
                  r.kind,
                  r.model_id,
                  r.stage,
                  r.status,
                  r.score_pct,
                  r.kld_mean,
                  r.same_top_p,
                  r.decode_tps,
                  r.prefill_tps,
                  r.cu_used,
                  r.artifact_path,
                  r.artifact_sha256,
                  r.notes,
                  r.payload_json,
                ),
            ),
          );
        }
      },
      catch: (cause) =>
        new HttpError({
          status: 503,
          message: `Failed to store agent runs in D1: ${cause instanceof Error ? cause.message : String(cause)}`,
        }),
    });

    return { ok: true as const, count: rows.length };
  });
}

function readAgentRuns(
  db: D1Database,
  limit: number,
  range: TimeRange,
  filters: { kind?: string | null; host?: string | null; model?: string | null; q?: string | null },
): Effect.Effect<{ runs: readonly AgentRun[]; totalCount: number; range: TimeRange }, HttpError> {
  const safeLimit = Math.min(Math.max(limit, 1), 2000);
  const sinceMs = rangeSinceMs(range);
  const whereClauses = ["ts_ms >= ?"];
  const params: unknown[] = [sinceMs];
  if (filters.kind) {
    whereClauses.push("kind = ?");
    params.push(filters.kind);
  }
  if (filters.host) {
    whereClauses.push("host = ?");
    params.push(filters.host);
  }
  if (filters.model) {
    whereClauses.push("model_id = ?");
    params.push(filters.model);
  }
  if (filters.q) {
    const like = `%${filters.q}%`;
    whereClauses.push("(run_id LIKE ? OR model_id LIKE ? OR stage LIKE ? OR notes LIKE ?)");
    params.push(like, like, like, like);
  }
  const whereSql = whereClauses.join(" AND ");

  return Effect.tryPromise({
    try: async () => {
      const [countRow, result] = await Promise.all([
        db
          .prepare(`SELECT COUNT(*) AS cnt FROM agent_runs WHERE ${whereSql}`)
          .bind(...params)
          .first<{ cnt: number }>(),
        db
          .prepare(
            `SELECT run_id, ts_ms, host, kind, model_id, stage, status,
                    score_pct, kld_mean, same_top_p, decode_tps, prefill_tps,
                    cu_used, artifact_path, artifact_sha256, notes, payload_json
             FROM agent_runs
             WHERE ${whereSql}
             ORDER BY ts_ms DESC
             LIMIT ?`,
          )
          .bind(...params, safeLimit)
          .all<RawAgentRunRow>(),
      ]);

      return {
        runs: (result.results ?? []).map(decodeAgentRunRow),
        totalCount: Number(countRow?.cnt ?? 0),
        range,
      };
    },
    catch: (cause) =>
      new HttpError({
        status: 503,
        message: `Failed to read agent runs: ${cause instanceof Error ? cause.message : String(cause)}`,
      }),
  });
}

function handleApi(request: Request, env: Env, url: URL): Effect.Effect<Response, HttpError> {
  if (request.method === "GET") {
    if (url.pathname === "/api/health") {
      return Effect.succeed(jsonResponse({ ok: true, service: "qwen4-dashboard", nowMs: Date.now() }));
    }

    if (url.pathname === "/api/status") {
      return readLatestSnapshot(env.DB).pipe(Effect.map((snap) => jsonResponse(snap)));
    }

    if (url.pathname === "/api/history") {
      const range = parseTimeRange(url.searchParams.get("range"), "all");
      const maxPoints = clampInt(
        url.searchParams.get("maxPoints") ?? url.searchParams.get("limit"),
        400,
        20,
        1000,
      );
      return readHistory(env.DB, range, maxPoints).pipe(Effect.map((res) => jsonResponse(res)));
    }

    if (url.pathname === "/api/inference") {
      const range = parseTimeRange(url.searchParams.get("range"), "all");
      const maxPoints = clampInt(
        url.searchParams.get("maxPoints") ?? url.searchParams.get("limit"),
        400,
        20,
        2000,
      );
      return readInferenceEvents(env.DB, range, maxPoints, {
        model: url.searchParams.get("model"),
        source: url.searchParams.get("source"),
      }).pipe(Effect.map((res) => jsonResponse(res)));
    }

    if (url.pathname === "/api/runs") {
      const limit = clampInt(url.searchParams.get("limit"), 500, 1, 2000);
      const range = parseTimeRange(url.searchParams.get("range"), "all");
      return readAgentRuns(env.DB, limit, range, {
        kind: url.searchParams.get("kind"),
        host: url.searchParams.get("host"),
        model: url.searchParams.get("model"),
        q: url.searchParams.get("q"),
      }).pipe(Effect.map((res) => jsonResponse(res)));
    }

    return Effect.fail(new HttpError({ status: 404, message: `Unknown API route: ${url.pathname}` }));
  }

  if (request.method === "POST") {
    return authorizeIngest(request, env).pipe(
      Effect.andThen(() => {
        if (url.pathname === "/api/snapshot") {
          return storeSnapshot(env.DB, request).pipe(Effect.map((ack) => jsonResponse(ack, 200)));
        }
        if (url.pathname === "/api/inference") {
          return storeInferenceEvents(env.DB, request).pipe(Effect.map((ack) => jsonResponse(ack, 200)));
        }
        if (url.pathname === "/api/runs") {
          return storeAgentRuns(env.DB, request).pipe(Effect.map((ack) => jsonResponse(ack, 200)));
        }
        return Effect.fail(new HttpError({ status: 404, message: `Unknown API route: ${url.pathname}` }));
      }),
    );
  }

  return Effect.fail(new HttpError({ status: 405, message: `Method not allowed: ${request.method}` }));
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    if (url.pathname.startsWith("/api/")) {
      const program = handleApi(request, env, url).pipe(
        Effect.catchTag("HttpError", (err) => Effect.succeed(jsonResponse({ error: err.message }, err.status))),
      );
      return Effect.runPromise(program);
    }
    return env.ASSETS.fetch(request);
  },
};
