# Qwen4 Jon's Latest Dashboard (Ratstack + TanStack + Cloudflare)

Full-stack TypeScript telemetry & architecture dashboard built with **Ratstack** (`Effect 4` + `Alchemy` IaC), **TanStack Router + Query**, **Tailwind CSS v4**, **Vite 8**, and **Cloudflare Workers + D1**.

## Local Development (live local gateway + STATE.md)

```powershell
cd dashboard
bun run dev
```

Opens at `http://127.0.0.1:4173`. In dev mode, Vite serves `/api/status` directly from `http://127.0.0.1:11435/status.json` enriched with live `../STATE.md` and `git -C ../research/external/PolyStrata` (never touches the RTX 3070 GPU).

## Verify Locally

```powershell
cd dashboard
bun run check        # tsc (app + worker) + oxlint + vitest + vite build
```

## Deploy to Cloudflare (Owner-Triggered Only)

```powershell
cd dashboard
bun run plan         # Alchemy dry-run diff
bun run deploy       # Deploys Worker + D1 + static SPA assets
```

To stream live telemetry from this PC to the deployed Cloudflare Worker:

```powershell
python dashboard/push_status.py --url https://<your-worker-url> --token <INGEST_TOKEN>
```
