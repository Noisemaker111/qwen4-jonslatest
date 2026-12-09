import { QueryClient, useQuery } from "@tanstack/react-query";
import { Schema } from "effect";
import {
  HistoryResponseSchema,
  InferenceResponseSchema,
  RunsResponseSchema,
  TelemetrySnapshotSchema,
  type HistoryResponse,
  type InferenceResponse,
  type RunsResponse,
  type TelemetrySnapshot,
  type TimeRange,
} from "./schema";

export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 3000,
      refetchOnWindowFocus: true,
      retry: 1,
    },
  },
});

async function fetchStatus(): Promise<TelemetrySnapshot> {
  const res = await fetch("/api/status", { headers: { accept: "application/json" } });
  if (!res.ok) {
    throw new Error(`GET /api/status failed (${res.status})`);
  }
  const raw = (await res.json()) as unknown;
  return Schema.decodeUnknownSync(TelemetrySnapshotSchema)(raw);
}

async function fetchHistory(range: TimeRange): Promise<HistoryResponse> {
  const res = await fetch(`/api/history?range=${encodeURIComponent(range)}`, {
    headers: { accept: "application/json" },
  });
  if (!res.ok) {
    return { points: [], range, totalCount: 0, downsampled: false };
  }
  const raw = (await res.json()) as unknown;
  return Schema.decodeUnknownSync(HistoryResponseSchema)(raw);
}

async function fetchInference(range: TimeRange): Promise<InferenceResponse> {
  const res = await fetch(`/api/inference?range=${encodeURIComponent(range)}`, {
    headers: { accept: "application/json" },
  });
  if (!res.ok) {
    return { events: [], latest: null, range, totalCount: 0, downsampled: false };
  }
  const raw = (await res.json()) as unknown;
  return Schema.decodeUnknownSync(InferenceResponseSchema)(raw);
}

async function fetchRuns(range: TimeRange, limit: number): Promise<RunsResponse> {
  const res = await fetch(
    `/api/runs?range=${encodeURIComponent(range)}&limit=${encodeURIComponent(String(limit))}`,
    { headers: { accept: "application/json" } },
  );
  if (!res.ok) {
    return { runs: [], totalCount: 0, range };
  }
  const raw = (await res.json()) as unknown;
  return Schema.decodeUnknownSync(RunsResponseSchema)(raw);
}

export function useTelemetryStatus() {
  return useQuery({
    queryKey: ["telemetry-status"],
    queryFn: fetchStatus,
    refetchInterval: 5000,
  });
}

export function useTelemetryHistory(range: TimeRange = "all") {
  return useQuery({
    queryKey: ["telemetry-history", range],
    queryFn: () => fetchHistory(range),
    refetchInterval: 15000,
  });
}

export function useInferenceEvents(range: TimeRange = "all") {
  return useQuery({
    queryKey: ["inference-events", range],
    queryFn: () => fetchInference(range),
    refetchInterval: 5000,
  });
}

export function useAgentRuns(range: TimeRange = "all", limit = 500) {
  return useQuery({
    queryKey: ["agent-runs", range, limit],
    queryFn: () => fetchRuns(range, limit),
    refetchInterval: 30000,
  });
}
