// tools/hf_verify.ts - prove a Hugging Face repo holds the same bytes as a local folder: `bun tools/hf_verify.ts <repo> <local dir> [--hash] [--samples N]`.
// Per file: size, the Hub's LFS sha256 against a local sha256 (--hash; reads the whole file), and N random 8 MiB
// ranges downloaded from the Hub and compared byte for byte with the local file (default 4). Exits 1 on any mismatch.
// Token: HF_TOKEN, else the one `hf auth login` saved. Used after every upload of a build (README "Off-PC copy").
import { createHash } from "node:crypto";
import { createReadStream, existsSync, openSync, readSync, closeSync, statSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

const RANGE = 8 * 1024 * 1024;
const args = process.argv.slice(2);
const flag = (name: string) => args.includes(name);
const opt = (name: string, fallback: number) => {
  const i = args.indexOf(name);
  return i >= 0 ? Number(args[i + 1]) : fallback;
};
const positional = args.filter((a, i) => !a.startsWith("--") && args[i - 1] !== "--samples");
const [repo, localDir] = positional;
if (!repo || !localDir) {
  console.error("usage: bun tools/hf_verify.ts <repo> <local dir> [--hash] [--samples N]");
  process.exit(2);
}
const samples = opt("--samples", 4);
const tokenPath = join(process.env.HF_HOME ?? join(homedir(), ".cache", "huggingface"), "token");
const token = process.env.HF_TOKEN ?? (existsSync(tokenPath) ? readFileSync(tokenPath, "utf8").trim() : "");
const auth: Record<string, string> = token ? { Authorization: `Bearer ${token}` } : {};

type Sibling = { rfilename: string; size?: number; lfs?: { sha256?: string; size?: number } };

async function hubFiles(): Promise<{ sha: string; files: Sibling[] }> {
  const res = await fetch(`https://huggingface.co/api/models/${repo}?blobs=true`, { headers: auth });
  if (!res.ok) throw new Error(`Hub listing ${res.status}: ${await res.text()}`);
  const info = (await res.json()) as { sha: string; siblings: Sibling[] };
  return { sha: info.sha, files: info.siblings };
}

/** Bytes [start, start+length) of one Hub file. The Hub redirects to a signed CDN URL that must not get our token. */
async function hubRange(sha: string, path: string, start: number, length: number): Promise<Uint8Array> {
  const range = { Range: `bytes=${start}-${start + length - 1}` };
  let url = `https://huggingface.co/${repo}/resolve/${sha}/${path.split("/").map(encodeURIComponent).join("/")}`;
  for (let hop = 0; hop < 6; hop++) {
    const sameHost = new URL(url).host === "huggingface.co";
    const res = await fetch(url, { headers: { ...range, ...(sameHost ? auth : {}) }, redirect: "manual" });
    if (res.status >= 300 && res.status < 400) {
      url = new URL(res.headers.get("location") ?? "", url).toString();
      continue;
    }
    if (res.status !== 206) throw new Error(`${path}: range request answered ${res.status}`);
    return new Uint8Array(await res.arrayBuffer());
  }
  throw new Error(`${path}: too many redirects`);
}

function localRange(file: string, start: number, length: number): Uint8Array {
  const buf = new Uint8Array(length);
  const fd = openSync(file, "r");
  try {
    let got = 0;
    while (got < length) {
      const n = readSync(fd, buf, got, length - got, start + got);
      if (n === 0) break;
      got += n;
    }
    return buf.subarray(0, got);
  } finally {
    closeSync(fd);
  }
}

function sha256(file: string): Promise<string> {
  return new Promise((resolve, reject) => {
    const hash = createHash("sha256");
    createReadStream(file, { highWaterMark: 8 * 1024 * 1024 })
      .on("data", (chunk) => hash.update(chunk))
      .on("end", () => resolve(hash.digest("hex")))
      .on("error", reject);
  });
}

const { sha, files } = await hubFiles();
console.log(`${repo} @ ${sha.slice(0, 10)}: ${files.length} files`);
let bad = 0;
let bytes = 0;
for (const f of files) {
  const local = join(localDir, f.rfilename);
  if (!existsSync(local)) {
    console.log(`  skip  ${f.rfilename} (not in ${localDir})`);
    continue;
  }
  const size = f.lfs?.size ?? f.size ?? -1;
  const localSize = statSync(local).size;
  const notes: string[] = [];
  let ok = size === localSize;
  notes.push(ok ? `size ${size}` : `SIZE hub ${size} != local ${localSize}`);
  if (ok && flag("--hash") && f.lfs?.sha256) {
    const mine = await sha256(local);
    const same = mine === f.lfs.sha256;
    ok &&= same;
    notes.push(same ? `sha256 ${mine.slice(0, 12)}` : `SHA256 hub ${f.lfs.sha256.slice(0, 12)} != local ${mine.slice(0, 12)}`);
  }
  if (ok && size > 0) {
    const n = size <= RANGE ? 1 : samples;
    for (let i = 0; i < n; i++) {
      const length = Math.min(RANGE, size);
      // first and last ranges always; the rest random
      const start = i === 0 ? 0 : i === 1 ? size - length : Math.floor(Math.random() * (size - length));
      const [hub, mine] = [await hubRange(sha, f.rfilename, start, length), localRange(local, start, length)];
      const same = hub.length === mine.length && Buffer.compare(Buffer.from(hub), Buffer.from(mine)) === 0;
      if (!same) {
        ok = false;
        notes.push(`BYTES differ at offset ${start}`);
        break;
      }
      bytes += length;
    }
    if (ok) notes.push(`${n} downloaded range${n > 1 ? "s" : ""} equal`);
  }
  if (!ok) bad++;
  console.log(`  ${ok ? "ok  " : "FAIL"}  ${f.rfilename}: ${notes.join(", ")}`);
}
console.log(bad ? `${bad} file(s) differ` : `all files match (${(bytes / 2 ** 20).toFixed(0)} MiB downloaded and compared)`);
process.exit(bad ? 1 : 0);
