-- Latest full telemetry snapshot pushed from the local gateway / push_status.py
CREATE TABLE IF NOT EXISTS telemetry_latest (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  seq INTEGER NOT NULL DEFAULT 0,
  source TEXT NOT NULL,
  received_at INTEGER NOT NULL,
  payload_json TEXT NOT NULL
);

-- Compact time-series metrics for remote charts (GPU, RAM, Colab CU, VPS load)
CREATE TABLE IF NOT EXISTS telemetry_history (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts INTEGER NOT NULL,
  gpu_util INTEGER,
  gpu_vram_mib INTEGER,
  gpu_temp_c INTEGER,
  gpu_power_w REAL,
  ram_used_gb REAL,
  colab_cu REAL,
  colab_rate REAL,
  vps_load_1m REAL,
  vps_disk_free_gb REAL,
  flagship_decode_tps REAL
);

CREATE INDEX IF NOT EXISTS idx_telemetry_history_ts ON telemetry_history(ts DESC);
