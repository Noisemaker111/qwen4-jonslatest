-- Permanent store for every real chat/API inference request (live + backfilled chat_timing)
CREATE TABLE IF NOT EXISTS inference_events (
  id TEXT PRIMARY KEY,
  ts_ms INTEGER NOT NULL,
  model_id TEXT NOT NULL,
  source TEXT NOT NULL DEFAULT 'gateway',
  status TEXT NOT NULL DEFAULT 'completed',
  prompt_tokens INTEGER,
  gen_tokens INTEGER,
  load_ms REAL,
  prefill_ms REAL,
  first_reasoning_ms REAL,
  first_tool_ms REAL,
  decode_ms REAL,
  decode_tps REAL,
  prefill_tps REAL,
  mtp_accepted INTEGER,
  mtp_drafted INTEGER,
  wall_ms REAL,
  error TEXT
);

CREATE INDEX IF NOT EXISTS idx_inference_events_ts ON inference_events(ts_ms DESC);
CREATE INDEX IF NOT EXISTS idx_inference_events_model_ts ON inference_events(model_id, ts_ms DESC);

-- Permanent searchable store for every benchmark, eval, KLD, and remote agent job
CREATE TABLE IF NOT EXISTS agent_runs (
  run_id TEXT PRIMARY KEY,
  ts_ms INTEGER NOT NULL,
  host TEXT NOT NULL DEFAULT 'pc',
  kind TEXT NOT NULL DEFAULT 'bench',
  model_id TEXT,
  stage TEXT,
  status TEXT NOT NULL DEFAULT 'completed',
  score_pct REAL,
  kld_mean REAL,
  same_top_p REAL,
  decode_tps REAL,
  prefill_tps REAL,
  cu_used REAL,
  artifact_path TEXT,
  artifact_sha256 TEXT,
  notes TEXT,
  payload_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_agent_runs_ts ON agent_runs(ts_ms DESC);
CREATE INDEX IF NOT EXISTS idx_agent_runs_kind_ts ON agent_runs(kind, ts_ms DESC);
CREATE INDEX IF NOT EXISTS idx_agent_runs_host_ts ON agent_runs(host, ts_ms DESC);
