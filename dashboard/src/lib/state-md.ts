import { asArr, asNullStr, asNum, asRec, asStr } from "./coerce.ts";
import type {
  ActiveRow,
  LiveState,
  StateItem,
} from "./schema";

function stripMd(text: string): string {
  return text
    .replace(/`([^`\n]+)`/g, "$1")
    .replace(/\*\*([^*\n]+?)\*\*/g, "$1")
    .replace(/(?<![.\w])\*([^*\s][^*\n]*?)\*(?!\w)/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
}

function splitTitleDetail(clean: string): [string, string] {
  const idx = clean.indexOf(":");
  if (idx > 0 && idx < clean.length - 1) {
    const head = clean.slice(0, idx).trim();
    const rest = clean.slice(idx + 1).trim();
    if (head && rest) return [head, rest];
  }
  return [clean, ""];
}

const IDLE_OWNER_RE = /^(?:free(?:\b.*)?|idle(?:\b.*)?|done(?:\b.*)?|built|none|unclaimed|—|-+)$/i;

export function parseStateMd(markdown: string): LiveState {
  let updated: string | null = null;
  let alias: string | null = null;
  let model: string | null = null;
  let engine: string | null = null;
  let measured: string | null = null;
  let targets: string | null = null;
  const latestItems: Array<{ label: string; value: string }> = [];
  const activeNow: ActiveRow[] = [];
  const recentLanded: StateItem[] = [];
  const openQueue: StateItem[] = [];

  if (!markdown.trim()) {
    return {
      updated,
      latest: { alias, model, engine, measured, targets, items: latestItems },
      activeNow,
      recentLanded,
      openQueue,
    };
  }

  const updMatch = /^\*?Updated:\s*([^|\n*]+)/m.exec(markdown);
  if (updMatch?.[1]) {
    updated = updMatch[1].trim();
  }

  const sections: Array<{ heading: string; lines: string[] }> = [];
  let current: { heading: string; lines: string[] } | null = null;
  for (const line of markdown.split(/\r?\n/)) {
    const hm = /^##\s+(.+?)\s*$/.exec(line);
    if (hm?.[1]) {
      current = { heading: hm[1].trim(), lines: [] };
      sections.push(current);
    } else if (current) {
      current.lines.push(line);
    }
  }

  for (const { heading, lines } of sections) {
    const low = heading.toLowerCase();
    if (low.startsWith("latest")) {
      const aliasMatch = /\(([^)]+)\)/.exec(heading);
      if (aliasMatch?.[1]) {
        alias = stripMd(aliasMatch[1]);
      }
      for (const line of lines) {
        const bm = /^\s*[-*]\s+(.+)$/.exec(line);
        if (!bm?.[1]) continue;
        const clean = stripMd(bm[1]);
        const [label, detail] = splitTitleDetail(clean);
        const value = detail || clean;
        latestItems.push({ label, value });
        const key = label.toLowerCase();
        if (key === "model") model = value;
        else if (key === "engine") engine = value;
        else if (key.startsWith("measured")) measured = value;
        else if (key.startsWith("target")) targets = value;
      }
    } else if (low.startsWith("active now")) {
      const rows: string[][] = [];
      for (const line of lines) {
        const trimmed = line.trim();
        if (trimmed.startsWith("|") && trimmed.endsWith("|")) {
          rows.push(
            trimmed
              .slice(1, -1)
              .split("|")
              .map((cell) => cell.trim()),
          );
        }
      }
      if (rows.length >= 2) {
        const headers = (rows[0] ?? []).map((h) => stripMd(h).toLowerCase());
        const colIndex = (needles: string[], fallback: number): number => {
          const found = headers.findIndex((h) => needles.some((n) => h.includes(n)));
          return found >= 0 ? found : fallback;
        };
        const areaIdx = colIndex(["area", "resource"], 0);
        const ownerIdx = colIndex(["owner", "thread"], 1);
        const doingIdx = colIndex(["doing", "status", "task"], 2);
        const filesIdx = colIndex(["file", "session"], 3);
        const updIdx = colIndex(["updated", "time"], 4);

        for (const row of rows.slice(1)) {
          if (row.every((c) => /^:?-+:?$/.test(c.replace(/\s+/g, "")) || c === "")) continue;
          const owner = stripMd(row[ownerIdx] ?? "");
          activeNow.push({
            area: stripMd(row[areaIdx] ?? ""),
            owner,
            doing: stripMd(row[doingIdx] ?? ""),
            files: stripMd(row[filesIdx] ?? ""),
            updated: stripMd(row[updIdx] ?? ""),
            isIdle: IDLE_OWNER_RE.test(owner),
          });
        }
      }
    } else if (low.startsWith("recent landed")) {
      for (const line of lines) {
        const bm = /^\s*[-*]\s+(.+)$/.exec(line);
        if (!bm?.[1]) continue;
        const clean = stripMd(bm[1]);
        const [title, detail] = splitTitleDetail(clean);
        recentLanded.push({ title, detail, text: clean });
      }
    } else if (low.startsWith("open")) {
      for (const line of lines) {
        const om = /^\s*(\d+)\.\s+(.+)$/.exec(line);
        const bm = om ? null : /^\s*[-*]\s+(.+)$/.exec(line);
        const raw = om?.[2] ?? bm?.[1];
        if (!raw) continue;
        const rank = om?.[1] ? Number(om[1]) : openQueue.length + 1;
        const clean = stripMd(raw);
        const [title, detail] = splitTitleDetail(clean);
        openQueue.push({ rank, title, detail, text: clean });
      }
    }
  }
  return {
    updated,
    latest: { alias, model, engine, measured, targets, items: latestItems },
    activeNow,
    recentLanded,
    openQueue,
  };
}

export function normalizeLiveState(rawLive: unknown, fallbackMd?: string): LiveState {
  const rec = asRec(rawLive);
  const rawActive = asArr(rec["active_now"] ?? rec["activeNow"]);
  const rawQueue = asArr(rec["open_queue"] ?? rec["openQueue"]);
  const rawLanded = asArr(rec["recent_landed"] ?? rec["recentLanded"]);
  if (rawActive.length === 0 && rawQueue.length === 0 && fallbackMd) {
    return parseStateMd(fallbackMd);
  }
  const flag = asRec(rec["latest"] ?? rec["flagship"]);
  const items = asArr(flag["items"]).map((it) => {
    const r = asRec(it);
    return { label: asStr(r["label"]), value: asStr(r["value"]) };
  });
  const activeNow: ActiveRow[] = rawActive.map((row) => {
    const r = asRec(row);
    const owner = asStr(r["owner"]);
    return {
      area: asStr(r["area"]),
      owner,
      doing: asStr(r["doing"]),
      files: asStr(r["files"]),
      updated: asStr(r["updated"]),
      isIdle: typeof r["is_idle"] === "boolean" ? r["is_idle"] : typeof r["isIdle"] === "boolean" ? r["isIdle"] : IDLE_OWNER_RE.test(owner),
    };
  });
  const mapItems = (arr: unknown[]): StateItem[] =>
    arr.map((it) => {
      const r = asRec(it);
      const rank = asNum(r["rank"]);
      return {
        title: asStr(r["title"]),
        detail: asStr(r["detail"]),
        text: asStr(r["text"]),
        ...(rank !== null ? { rank } : {}),
      };
    });

  return {
    updated: asNullStr(rec["updated"]),
    latest: {
      alias: asNullStr(flag["alias"]),
      model: asNullStr(flag["model"]),
      engine: asNullStr(flag["engine"]),
      measured: asNullStr(flag["measured"]),
      targets: asNullStr(flag["targets"]),
      items,
    },
    activeNow,
    recentLanded: mapItems(rawLanded),
    openQueue: mapItems(rawQueue),
  };
}

