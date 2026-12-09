import { Link, Outlet, createRootRoute } from "@tanstack/react-router";
import { useEffect, useState } from "react";
import { formatAgeMs, formatDetroitFull } from "@/lib/format";
import { getSnapshotFreshness, type FreshnessLevel } from "@/lib/snapshot";
import { useTelemetryStatus } from "@/lib/query";

const FRESHNESS_TONE: Record<FreshnessLevel, string> = {
  fresh: "var(--ok)",
  aging: "var(--warn)",
  stale: "var(--danger)",
  unavailable: "var(--warn)",
};

const THEME_STORAGE_KEY = "qwen4-dashboard-theme-v2";

function getInitialTheme(): "light" | "dark" {
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    // ignore storage errors
  }
  return "light";
}

function RootLayout() {
  const { data, isFetching, refetch } = useTelemetryStatus();
  const [theme, setTheme] = useState<"light" | "dark">(getInitialTheme);
  const [nowMs, setNowMs] = useState(() => Date.now());

  useEffect(() => {
    document.documentElement.dataset["theme"] = theme;
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 5000);
    return () => window.clearInterval(id);
  }, []);

  const sourceLabel =
    data?.meta.source === "live-gateway"
      ? "Local Gateway"
      : data?.meta.source === "d1-snapshot"
        ? "Live D1"
        : "Baseline";

  const freshness = data ? getSnapshotFreshness(data.meta, nowMs) : null;
  const freshnessTone = freshness ? FRESHNESS_TONE[freshness.level] : "var(--ink-muted)";

  return (
    <div className="min-h-screen flex flex-col bg-[var(--bg)] text-[var(--ink)]">
      <header className="sticky top-0 z-30 border-b border-[var(--rule)] bg-[var(--surface)]/95 backdrop-blur-sm">
        <div className="mx-auto max-w-[1440px] px-3 sm:px-5 py-2 sm:py-0 sm:h-12 flex flex-wrap sm:flex-nowrap items-center justify-between gap-2 sm:gap-3">
          <div className="flex items-center gap-3 sm:gap-5 min-w-0">
            <Link to="/" className="flex items-center gap-2 whitespace-nowrap">
              <span
                className="w-2 h-2 rounded-full shrink-0"
                style={{ backgroundColor: freshnessTone }}
              />
              <span className="font-semibold text-sm tracking-tight text-[var(--ink)]">Qwen4 Telemetry</span>
              <span className="hidden md:inline-block mono text-[11px] text-[var(--ink-muted)] border-l border-[var(--rule)] pl-2.5">
                qwen4-jonslatest
              </span>
            </Link>

            <nav className="hidden sm:flex items-center gap-0.5 text-xs" aria-label="Primary">
              {(
                [
                  ["/", "Overview"],
                  ["/fleet", "Fleet"],
                  ["/history", "History"],
                  ["/architecture", "Architecture"],
                ] as const
              ).map(([to, label]) => (
                <Link
                  key={to}
                  to={to}
                  activeOptions={{ exact: to === "/" }}
                  className="px-2.5 py-1.5 rounded-md whitespace-nowrap text-[var(--ink-muted)] hover:text-[var(--ink)] hover:bg-[var(--surface-subtle)] [&.active]:text-[var(--ink)] [&.active]:bg-[var(--surface-subtle)] [&.active]:font-semibold transition-colors"
                >
                  {label}
                </Link>
              ))}
            </nav>
          </div>

          <div className="flex items-center gap-2 text-xs mono shrink-0">
            <span
              className="hidden sm:inline-flex items-center gap-1.5 text-[11px] text-[var(--ink-muted)] pr-1"
              title={
                data
                  ? `Snapshot source: ${sourceLabel} · Received ${formatDetroitFull(data.meta.receivedAtMs)}`
                  : "Loading telemetry"
              }
            >
              <span className="inline-block w-1.5 h-1.5 rounded-full" style={{ backgroundColor: freshnessTone }} />
              <span className="text-[var(--ink-secondary)] font-medium">{sourceLabel}</span>
              {freshness ? (
                <span style={{ color: freshness.level === "fresh" ? "var(--ink-muted)" : freshnessTone }}>
                  · {freshness.ageMs !== null && data ? formatAgeMs(data.meta.receivedAtMs, nowMs) : freshness.label}
                </span>
              ) : null}
              <span className="hidden lg:inline text-[var(--ink-dim)]">· Detroit EST</span>
            </span>

            <button
              type="button"
              onClick={() => void refetch()}
              className="px-2.5 py-1 rounded-md border border-[var(--rule-strong)] bg-[var(--surface)] text-[var(--ink)] hover:border-[var(--accent)] transition-colors cursor-pointer text-[11px]"
              title="Refresh telemetry now"
            >
              {isFetching ? "Syncing…" : "Sync"}
            </button>

            <button
              type="button"
              onClick={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
              className="px-2.5 py-1 rounded-md border border-[var(--rule)] bg-[var(--surface-subtle)] text-[var(--ink-secondary)] hover:text-[var(--ink)] hover:border-[var(--rule-strong)] transition-colors cursor-pointer text-[11px]"
              title="Toggle light/dark theme"
            >
              {theme === "dark" ? "Light" : "Dark"}
            </button>
          </div>

          <nav
            className="flex sm:hidden items-center gap-1 text-xs w-full pt-1.5 border-t border-[var(--rule)] overflow-x-auto"
            aria-label="Primary mobile"
          >
            {(
              [
                ["/", "Overview"],
                ["/fleet", "Fleet"],
                ["/history", "History"],
                ["/architecture", "Architecture"],
              ] as const
            ).map(([to, label]) => (
              <Link
                key={to}
                to={to}
                activeOptions={{ exact: to === "/" }}
                className="px-2.5 py-1 rounded-md whitespace-nowrap text-[var(--ink-muted)] hover:text-[var(--ink)] hover:bg-[var(--surface-subtle)] [&.active]:text-[var(--ink)] [&.active]:bg-[var(--surface-subtle)] [&.active]:font-semibold transition-colors"
              >
                {label}
              </Link>
            ))}
          </nav>
        </div>
      </header>

      <main className="mx-auto w-full max-w-[1440px] px-3 sm:px-5 py-4 flex-1">
        <Outlet />
      </main>

      <footer className="border-t border-[var(--rule)] bg-[var(--surface)] py-2.5 text-[11px] text-[var(--ink-muted)]">
        <div className="mx-auto max-w-[1440px] px-3 sm:px-5 flex flex-wrap items-center justify-between gap-2 mono">
          <span>ollama/qwen4-jonslatest · PolyStrata BasinKV 266K · RTX 3070 8 GB + Ryzen 9 3900X</span>
          <div className="flex flex-wrap items-center gap-3">
            <span>All times America/Detroit (EST/EDT)</span>
            <span>·</span>
            <Link
              to="/architecture"
              hash="credits"
              className="text-[var(--ink-secondary)] hover:text-[var(--accent-bright)] hover:underline"
            >
              Credits &amp; Research
            </Link>
            <span>·</span>
            <span>Cloudflare Workers + D1</span>
          </div>
        </div>
      </footer>
    </div>
  );
}

export const Route = createRootRoute({
  component: RootLayout,
});
