-- One name for what Jon runs: "latest" (qwen4-jonslatest). Renaming keeps every stored history row.
ALTER TABLE telemetry_history RENAME COLUMN flagship_decode_tps TO latest_decode_tps;
