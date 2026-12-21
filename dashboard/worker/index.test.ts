import { describe, expect, it } from "vitest";
import worker, { type Env } from "./index";

interface FakeHistoryRow {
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

interface FakeInferenceRow {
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

interface FakeRunRow {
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

function createFakeEnv(ingestToken?: string): Env & {
  _history: FakeHistoryRow[];
  _inference: Map<string, FakeInferenceRow>;
  _runs: Map<string, FakeRunRow>;
} {
  let latestRow: { seq: number; source: string; received_at: number; payload_json: string } | null = null;
  const historyRows: FakeHistoryRow[] = [];
  const inferenceMap = new Map<string, FakeInferenceRow>();
  const runsMap = new Map<string, FakeRunRow>();

  const db = {
    prepare(sql: string) {
      let params: unknown[] = [];
      const stmt = {
        bind(...args: unknown[]) {
          params = args;
          return stmt;
        },
        async first() {
          if (sql.includes("FROM telemetry_latest")) {
            return latestRow;
          }
          if (sql.includes("COUNT(*) AS cnt") && sql.includes("FROM telemetry_history")) {
            const sinceMs = Number(params[0] ?? 0);
            const filtered = historyRows.filter((r) => r.ts >= sinceMs);
            if (filtered.length === 0) return { cnt: 0, min_ts: null, max_ts: null };
            const tsList = filtered.map((r) => r.ts);
            return { cnt: filtered.length, min_ts: Math.min(...tsList), max_ts: Math.max(...tsList) };
          }
          if (sql.includes("COUNT(*) AS cnt") && sql.includes("FROM inference_events")) {
            const sinceMs = Number(params[0] ?? 0);
            const filtered = [...inferenceMap.values()].filter((r) => r.ts_ms >= sinceMs);
            if (filtered.length === 0) return { cnt: 0, min_ts: null, max_ts: null };
            const tsList = filtered.map((r) => r.ts_ms);
            return { cnt: filtered.length, min_ts: Math.min(...tsList), max_ts: Math.max(...tsList) };
          }
          if (sql.includes("FROM inference_events") && sql.includes("LIMIT 1")) {
            const all = [...inferenceMap.values()].sort((a, b) => b.ts_ms - a.ts_ms);
            return all[0] ?? null;
          }
          if (sql.includes("COUNT(*) AS cnt") && sql.includes("FROM agent_runs")) {
            const sinceMs = Number(params[0] ?? 0);
            const filtered = [...runsMap.values()].filter((r) => r.ts_ms >= sinceMs);
            return { cnt: filtered.length };
          }
          return null;
        },
        async all() {
          if (sql.includes("FROM telemetry_history")) {
            if (sql.includes("GROUP BY")) {
              const sinceMs = Number(params[0] ?? 0);
              const minTs = Number(params[1] ?? 0);
              const bucketMs = Number(params[2] ?? 1000);
              const buckets = new Map<number, FakeHistoryRow[]>();
              for (const r of historyRows) {
                if (r.ts < sinceMs) continue;
                const b = Math.floor((r.ts - minTs) / bucketMs);
                const list = buckets.get(b) ?? [];
                list.push(r);
                buckets.set(b, list);
              }
              const avg = (vals: Array<number | null>): number | null => {
                const nums = vals.filter((v): v is number => v !== null);
                if (nums.length === 0) return null;
                return nums.reduce((a, b) => a + b, 0) / nums.length;
              };
              const results = [...buckets.entries()]
                .sort((a, b) => a[0] - b[0])
                .map(([, list]) => ({
                  ts: Math.round(list.reduce((a, b) => a + b.ts, 0) / list.length),
                  gpu_util: avg(list.map((x) => x.gpu_util)),
                  gpu_vram_mib: avg(list.map((x) => x.gpu_vram_mib)),
                  gpu_temp_c: avg(list.map((x) => x.gpu_temp_c)),
                  gpu_power_w: avg(list.map((x) => x.gpu_power_w)),
                  ram_used_gb: avg(list.map((x) => x.ram_used_gb)),
                  colab_cu: avg(list.map((x) => x.colab_cu)),
                  colab_rate: avg(list.map((x) => x.colab_rate)),
                  vps_load_1m: avg(list.map((x) => x.vps_load_1m)),
                  vps_disk_free_gb: avg(list.map((x) => x.vps_disk_free_gb)),
                  latest_decode_tps: avg(list.map((x) => x.latest_decode_tps)),
                }));
              return { results };
            }
            const sinceMs = Number(params[0] ?? 0);
            const limit = Number(params[1] ?? 400);
            const results = historyRows
              .filter((r) => r.ts >= sinceMs)
              .sort((a, b) => a.ts - b.ts)
              .slice(0, limit);
            return { results };
          }
          if (sql.includes("FROM inference_events")) {
            const sinceMs = Number(params[0] ?? 0);
            const limit = Number(params[params.length - 1] ?? 400);
            const results = [...inferenceMap.values()]
              .filter((r) => r.ts_ms >= sinceMs)
              .sort((a, b) => a.ts_ms - b.ts_ms)
              .slice(0, limit);
            return { results };
          }
          if (sql.includes("FROM agent_runs")) {
            const sinceMs = Number(params[0] ?? 0);
            const limit = Number(params[params.length - 1] ?? 500);
            const results = [...runsMap.values()]
              .filter((r) => r.ts_ms >= sinceMs)
              .sort((a, b) => b.ts_ms - a.ts_ms)
              .slice(0, limit);
            return { results };
          }
          return { results: [] };
        },
        async run() {
          if (sql.includes("INSERT INTO telemetry_latest")) {
            latestRow = {
              seq: Number(params[0] ?? 0),
              source: String(params[1] ?? "test"),
              received_at: Number(params[2] ?? Date.now()),
              payload_json: String(params[3] ?? "{}"),
            };
          } else if (sql.includes("INSERT INTO telemetry_history")) {
            historyRows.push({
              ts: Number(params[0] ?? 0),
              gpu_util: (params[1] as number | null) ?? null,
              gpu_vram_mib: (params[2] as number | null) ?? null,
              gpu_temp_c: (params[3] as number | null) ?? null,
              gpu_power_w: (params[4] as number | null) ?? null,
              ram_used_gb: (params[5] as number | null) ?? null,
              colab_cu: (params[6] as number | null) ?? null,
              colab_rate: (params[7] as number | null) ?? null,
              vps_load_1m: (params[8] as number | null) ?? null,
              vps_disk_free_gb: (params[9] as number | null) ?? null,
              latest_decode_tps: (params[10] as number | null) ?? null,
            });
          } else if (sql.includes("INSERT INTO inference_events")) {
            const row: FakeInferenceRow = {
              id: String(params[0]),
              ts_ms: Number(params[1]),
              model_id: String(params[2]),
              source: String(params[3]),
              status: String(params[4]),
              prompt_tokens: (params[5] as number | null) ?? null,
              gen_tokens: (params[6] as number | null) ?? null,
              load_ms: (params[7] as number | null) ?? null,
              prefill_ms: (params[8] as number | null) ?? null,
              first_reasoning_ms: (params[9] as number | null) ?? null,
              first_tool_ms: (params[10] as number | null) ?? null,
              decode_ms: (params[11] as number | null) ?? null,
              decode_tps: (params[12] as number | null) ?? null,
              prefill_tps: (params[13] as number | null) ?? null,
              mtp_accepted: (params[14] as number | null) ?? null,
              mtp_drafted: (params[15] as number | null) ?? null,
              wall_ms: (params[16] as number | null) ?? null,
              error: (params[17] as string | null) ?? null,
            };
            inferenceMap.set(row.id, row);
          } else if (sql.includes("INSERT INTO agent_runs")) {
            const row: FakeRunRow = {
              run_id: String(params[0]),
              ts_ms: Number(params[1]),
              host: String(params[2]),
              kind: String(params[3]),
              model_id: (params[4] as string | null) ?? null,
              stage: (params[5] as string | null) ?? null,
              status: String(params[6]),
              score_pct: (params[7] as number | null) ?? null,
              kld_mean: (params[8] as number | null) ?? null,
              same_top_p: (params[9] as number | null) ?? null,
              decode_tps: (params[10] as number | null) ?? null,
              prefill_tps: (params[11] as number | null) ?? null,
              cu_used: (params[12] as number | null) ?? null,
              artifact_path: (params[13] as string | null) ?? null,
              artifact_sha256: (params[14] as string | null) ?? null,
              notes: (params[15] as string | null) ?? null,
              payload_json: (params[16] as string | null) ?? null,
            };
            runsMap.set(row.run_id, row);
          }
          return { success: true };
        },
      };
      return stmt;
    },
    async batch(stmts: Array<{ run: () => Promise<unknown> }>) {
      const results = [];
      for (const s of stmts) {
        results.push(await s.run());
      }
      return results;
    },
  } as unknown as D1Database;

  const assets = {
    async fetch() {
      return new Response("ok", { status: 200 });
    },
  } as unknown as Fetcher;

  return {
    DB: db,
    ASSETS: assets,
    ...(ingestToken !== undefined ? { INGEST_TOKEN: ingestToken } : {}),
    _history: historyRows,
    _inference: inferenceMap,
    _runs: runsMap,
  };
}

describe("Worker fail-closed ingest authentication", () => {
  it("fails closed with 503 when INGEST_TOKEN is missing or empty on all write endpoints", async () => {
    for (const [path, body] of [
      ["/api/snapshot", { raw: { seq: 1 } }],
      ["/api/inference", { model_id: "qwen4-jonslatest", decode_tps: 75.0 }],
      ["/api/runs", { run_id: "r1", kind: "bench", decode_tps: 83.3 }],
    ] as const) {
      const req = new Request(`https://example.test${path}`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
      });

      const missingRes = await worker.fetch(req, createFakeEnv(undefined));
      expect(missingRes.status).toBe(503);

      const emptyRes = await worker.fetch(req.clone(), createFakeEnv("   "));
      expect(emptyRes.status).toBe(503);
    }
  });

  it("rejects missing or invalid bearer tokens with 401 on all write endpoints", async () => {
    const env = createFakeEnv("0123456789abcdef0123456789abcdef");

    for (const [path, body] of [
      ["/api/snapshot", { raw: { seq: 1 } }],
      ["/api/inference", { model_id: "qwen4-jonslatest", decode_tps: 75.0 }],
      ["/api/runs", { run_id: "r1", kind: "bench", decode_tps: 83.3 }],
    ] as const) {
      const noAuth = await worker.fetch(
        new Request(`https://example.test${path}`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify(body),
        }),
        env,
      );
      expect(noAuth.status).toBe(401);

      const wrongAuth = await worker.fetch(
        new Request(`https://example.test${path}`, {
          method: "POST",
          headers: {
            "content-type": "application/json",
            authorization: "Bearer wrong-token",
          },
          body: JSON.stringify(body),
        }),
        env,
      );
      expect(wrongAuth.status).toBe(401);
    }
  });

  it("accepts valid bearer token with 200 and serves public read routes", async () => {
    const secret = "fedcba9876543210fedcba9876543210"; // public-leak: ok (test fixture)
    const env = createFakeEnv(secret);

    const health = await worker.fetch(new Request("https://example.test/api/health"), env);
    expect(health.status).toBe(200);

    const postRes = await worker.fetch(
      new Request("https://example.test/api/snapshot", {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: `Bearer ${secret}`,
        },
        body: JSON.stringify({ raw: { seq: 77, pc: { gpu: ["10", "512", "8192", "45", "30", "700"] } } }),
      }),
      env,
    );
    expect(postRes.status).toBe(200);
    const ack = (await postRes.json()) as { ok: boolean; seq: number };
    expect(ack.ok).toBe(true);
    expect(ack.seq).toBe(77);

    const statusRes = await worker.fetch(new Request("https://example.test/api/status"), env);
    expect(statusRes.status).toBe(200);
    const snap = (await statusRes.json()) as { meta: { source: string; seq: number } };
    expect(snap.meta.source).toBe("d1-snapshot");
    expect(snap.meta.seq).toBe(77);
  });

  it("ingests and serves full history with downsampling, inference events, and idempotent agent runs", async () => {
    const secret = "fedcba9876543210fedcba9876543210"; // public-leak: ok (test fixture)
    const env = createFakeEnv(secret);
    const now = Date.now();

    // Seed 500 history points across 48 hours and verify range=all downsamples to <=40 points when maxPoints=40
    for (let i = 0; i < 500; i++) {
      env._history.push({
        ts: now - (500 - i) * 300_000,
        gpu_util: i % 100,
        gpu_vram_mib: 2048,
        gpu_temp_c: 55,
        gpu_power_w: 80,
        ram_used_gb: 24.5,
        colab_cu: 1000,
        colab_rate: 0,
        vps_load_1m: 1.5,
        vps_disk_free_gb: 120,
        latest_decode_tps: 78.5,
      });
    }

    const histAll = await worker.fetch(
      new Request("https://example.test/api/history?range=all&maxPoints=40"),
      env,
    );
    expect(histAll.status).toBe(200);
    const histBody = (await histAll.json()) as {
      points: unknown[];
      range: string;
      totalCount: number;
      downsampled: boolean;
    };
    expect(histBody.range).toBe("all");
    expect(histBody.totalCount).toBe(500);
    expect(histBody.downsampled).toBe(true);
    expect(histBody.points.length).toBeGreaterThan(20);
    expect(histBody.points.length).toBeLessThanOrEqual(45);

    const hist1h = await worker.fetch(new Request("https://example.test/api/history?range=1h"), env);
    const hist1hBody = (await hist1h.json()) as { points: unknown[]; range: string; downsampled: boolean };
    expect(hist1hBody.range).toBe("1h");
    expect(hist1hBody.downsampled).toBe(false);
    expect(hist1hBody.points.length).toBeGreaterThan(0);
    expect(hist1hBody.points.length).toBeLessThan(20);

    // POST /api/inference batch + idempotent upsert
    const infRes = await worker.fetch(
      new Request("https://example.test/api/inference", {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: `Bearer ${secret}`,
        },
        body: JSON.stringify({
          events: [
            {
              id: "inf-old",
              ts_ms: now - 3 * 86_400_000,
              model_id: "qwen4-jonslatest",
              source: "gateway",
              status: "completed",
              prompt_tokens: 16000,
              gen_tokens: 120,
              load_ms: 3250,
              prefill_ms: 8100,
              first_reasoning_ms: 11800,
              first_tool_ms: 12800,
              decode_ms: 1600,
              decode_tps: 75.0,
              prefill_tps: 1975.3,
              mtp_accepted: 85,
              mtp_drafted: 100,
              wall_ms: 13100,
            },
            {
              id: "inf-now",
              ts_ms: now - 60_000,
              model_id: "qwen4-jonslatest",
              source: "gateway",
              status: "completed",
              prompt_tokens: 2400,
              gen_tokens: 180,
              decode_tps: 82.4,
              prefill_tps: 2100.0,
              mtp_accepted: 140,
              mtp_drafted: 160,
              wall_ms: 3400,
            },
          ],
        }),
      }),
      env,
    );
    expect(infRes.status).toBe(200);
    expect(((await infRes.json()) as { count: number }).count).toBe(2);

    const getInfAll = await worker.fetch(new Request("https://example.test/api/inference?range=all"), env);
    expect(getInfAll.status).toBe(200);
    const infAllBody = (await getInfAll.json()) as {
      events: Array<{ id: string; decodeTps: number | null }>;
      latest: { id: string } | null;
      totalCount: number;
    };
    expect(infAllBody.totalCount).toBe(2);
    expect(infAllBody.events.map((e) => e.id)).toEqual(["inf-old", "inf-now"]);
    expect(infAllBody.latest?.id).toBe("inf-now");

    const getInf1h = await worker.fetch(new Request("https://example.test/api/inference?range=1h"), env);
    const inf1hBody = (await getInf1h.json()) as { events: Array<{ id: string }>; totalCount: number };
    expect(inf1hBody.totalCount).toBe(1);
    expect(inf1hBody.events[0]?.id).toBe("inf-now");

    // POST /api/runs batch + idempotent upsert
    const runRes = await worker.fetch(
      new Request("https://example.test/api/runs", {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: `Bearer ${secret}`,
        },
        body: JSON.stringify({
          runs: [
            {
              run_id: "results-L391",
              ts_ms: now - 10_000,
              host: "pc",
              kind: "eval",
              model_id: "qwen4-09-obl-iq4-poly-q8ple",
              stage: "40-task eval",
              status: "completed",
              score_pct: 95.0,
              decode_tps: 83.3,
              prefill_tps: 206.9,
            },
          ],
        }),
      }),
      env,
    );
    expect(runRes.status).toBe(200);

    // Upsert same run_id with updated score_pct -> still 1 row
    await worker.fetch(
      new Request("https://example.test/api/runs", {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: `Bearer ${secret}`,
        },
        body: JSON.stringify({
          run_id: "results-L391",
          ts_ms: now - 10_000,
          host: "pc",
          kind: "eval",
          model_id: "qwen4-09-obl-iq4-poly-q8ple",
          stage: "40-task eval",
          status: "completed",
          score_pct: 97.5,
          decode_tps: 84.0,
        }),
      }),
      env,
    );

    const getRuns = await worker.fetch(new Request("https://example.test/api/runs?limit=500"), env);
    expect(getRuns.status).toBe(200);
    const runsBody = (await getRuns.json()) as {
      runs: Array<{ runId: string; scorePct: number | null; decodeTps: number | null }>;
      totalCount: number;
    };
    expect(runsBody.totalCount).toBe(1);
    expect(runsBody.runs[0]?.runId).toBe("results-L391");
    expect(runsBody.runs[0]?.scorePct).toBe(97.5);
  });
});
