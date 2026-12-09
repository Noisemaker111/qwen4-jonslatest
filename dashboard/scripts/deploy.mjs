// Plan or deploy the Ratstack Cloudflare dashboard:
//   bun run plan               (dry-run diff for prod)
//   bun run deploy             (deploy to prod — owner-triggered only)
//   bun run deploy preview     (deploy a preview stage)
import { spawnSync } from "node:child_process";
import { randomBytes } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const root = join(import.meta.dirname, "..");
const tokenFile = join(root, ".ingest-token");
const [action = "plan", stage = "prod"] = process.argv.slice(2);
if (!["plan", "deploy", "destroy"].includes(action)) {
  throw new Error(`Unknown action ${action}: use plan, deploy or destroy.`);
}
if (action === "destroy" && stage === "prod") {
  throw new Error("Refused: destroy on prod must be run explicitly by hand.");
}

function ensureIngestToken(sourceEnv) {
  const fromEnv =
    sourceEnv["DASHBOARD_INGEST_TOKEN"]?.trim() ||
    sourceEnv["INGEST_TOKEN"]?.trim() ||
    "";
  if (fromEnv.length >= 16) {
    return fromEnv;
  }
  if (existsSync(tokenFile)) {
    const existing = readFileSync(tokenFile, "utf8").trim();
    if (existing.length >= 16) {
      return existing;
    }
    throw new Error("dashboard/.ingest-token exists but is empty or shorter than 16 characters.");
  }
  const generated = randomBytes(32).toString("hex");
  writeFileSync(tokenFile, `${generated}\n`, { encoding: "utf8", mode: 0o600, flag: "wx" });
  console.log("Initialized gitignored dashboard/.ingest-token (32-byte random hex secret; value hidden).");
  return generated;
}

const env = { ...process.env, CLOUDFLARE_ACCOUNT_ID: "<cloudflare-account-id>" };
if (action !== "destroy") {
  const ingestToken = ensureIngestToken(env);
  env["INGEST_TOKEN"] = ingestToken;
  env["DASHBOARD_INGEST_TOKEN"] = ingestToken;
}

if (!env["CLOUDFLARE_API_TOKEN"]) {
  const login = spawnSync("bunx", ["wrangler", "auth", "token", "--json"], {
    cwd: root,
    encoding: "utf8",
    shell: process.platform === "win32",
  });
  const start = (login.stdout ?? "").indexOf("{");
  const token =
    login.status === 0 && start >= 0 ? JSON.parse(login.stdout.slice(start)).token : undefined;
  if (!token) {
    throw new Error("No Cloudflare login: set CLOUDFLARE_API_TOKEN or run `bunx wrangler login`.");
  }
  env["CLOUDFLARE_API_TOKEN"] = token;
}

if (action !== "destroy") {
  const built = spawnSync("bun", ["run", "build"], {
    cwd: root,
    stdio: "inherit",
    shell: process.platform === "win32",
  });
  if (built.status !== 0) process.exit(built.status ?? 1);
}

const cli = join(root, "node_modules", "alchemy", "bin", "cli.js");
const result = spawnSync(
  process.execPath,
  [cli, action, "--stage", stage, "--no-input", ...(action === "plan" ? [] : ["--yes"])],
  { cwd: root, env, stdio: "inherit" },
);
process.exit(result.status ?? 1);
