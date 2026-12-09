import * as Cloudflare from "@alchemy.run/cloudflare";
import * as Alchemy from "alchemy";
import * as RemovalPolicy from "alchemy/RemovalPolicy";
import { Effect, Redacted } from "effect";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

const CLOUDFLARE_ACCOUNT = "<cloudflare-account-id>";
const TOKEN_FILE = join(import.meta.dirname, ".ingest-token");

function resolveIngestToken(): Effect.Effect<Redacted.Redacted<string>> {
  return Effect.sync(() => {
    const fromEnv =
      process.env["DASHBOARD_INGEST_TOKEN"]?.trim() ||
      process.env["INGEST_TOKEN"]?.trim() ||
      "";
    if (fromEnv.length >= 16) {
      return Redacted.make(fromEnv);
    }
    if (existsSync(TOKEN_FILE)) {
      const fromFile = readFileSync(TOKEN_FILE, "utf8").trim();
      if (fromFile.length >= 16) {
        return Redacted.make(fromFile);
      }
    }
    throw new Error(
      "Missing or short INGEST_TOKEN: set DASHBOARD_INGEST_TOKEN (>=16 chars) or run via `bun run plan` / `bun run deploy` to initialize gitignored dashboard/.ingest-token.",
    );
  });
}

export default Alchemy.Stack(
  "Qwen4Dashboard",
  {
    providers: Cloudflare.providers(),
    state: Cloudflare.state({
      workerName: "qwen4-dashboard-state",
      accountId: CLOUDFLARE_ACCOUNT,
    }),
  },
  Effect.gen(function* qwen4Dashboard() {
    const stage = yield* Alchemy.Stage;
    const live = stage === "prod";
    const ingestToken = yield* resolveIngestToken();

    const db = yield* Cloudflare.D1.Database("Telemetry", {
      primaryLocationHint: "enam",
      migrations: join(import.meta.dirname, "migrations"),
    }).pipe(RemovalPolicy.retain(live));

    const worker = yield* Cloudflare.Worker("Dashboard", {
      name: live ? "qwen4-dashboard" : `qwen4-dashboard-${stage}`,
      main: join(import.meta.dirname, "worker", "index.ts"),
      assets: {
        directory: join(import.meta.dirname, "dist"),
        notFoundHandling: "single-page-application",
      },
      compatibility: { date: "2026-08-29" },
      observability: { enabled: true },
      env: {
        DB: db,
        INGEST_TOKEN: ingestToken,
      },
    });

    return { url: worker.url };
  }),
);
