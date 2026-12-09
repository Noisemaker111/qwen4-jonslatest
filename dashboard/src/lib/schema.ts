import { Schema } from "effect";

export const GpuReadingSchema = Schema.Struct({
  utilPct: Schema.NullOr(Schema.Number),
  vramUsedMib: Schema.NullOr(Schema.Number),
  vramTotalMib: Schema.NullOr(Schema.Number),
  tempC: Schema.NullOr(Schema.Number),
  powerW: Schema.NullOr(Schema.Number),
  clockMhz: Schema.NullOr(Schema.Number),
  fanPct: Schema.optionalKey(Schema.NullOr(Schema.Number)),
});

export type GpuReading = typeof GpuReadingSchema.Type;

export const RamReadingSchema = Schema.Struct({
  usedGb: Schema.Number,
  totalGb: Schema.Number,
  pct: Schema.Number,
});

export type RamReading = typeof RamReadingSchema.Type;

export const ProcEntrySchema = Schema.Struct({
  name: Schema.String,
  cmd: Schema.String,
  ageS: Schema.Number,
  ramMb: Schema.Number,
});

export type ProcEntry = typeof ProcEntrySchema.Type;

export const LogEntrySchema = Schema.Struct({
  name: Schema.String,
  kb: Schema.Number,
  ageS: Schema.Number,
});

export const LatestLogSchema = Schema.Struct({
  name: Schema.String,
  ageS: Schema.Number,
  lines: Schema.Array(Schema.String),
});

export const KldEntrySchema = Schema.Struct({
  label: Schema.String,
  kld: Schema.Number,
  top: Schema.NullOr(Schema.Number),
  source: Schema.String,
});

export type KldEntry = typeof KldEntrySchema.Type;

export const BenchmarkRunSchema = Schema.Struct({
  n: Schema.Number,
  label: Schema.String,
  model: Schema.NullOr(Schema.String),
  tps: Schema.NullOr(Schema.Number),
  code: Schema.NullOr(Schema.Number),
  prose: Schema.NullOr(Schema.Number),
  edit: Schema.NullOr(Schema.Number),
  prefill: Schema.NullOr(Schema.Number),
  accept: Schema.NullOr(Schema.Number),
  loadS: Schema.NullOr(Schema.Number),
  vram: Schema.NullOr(Schema.Number),
  ctx: Schema.NullOr(Schema.Number),
  kv: Schema.NullOr(Schema.String),
  spec: Schema.NullOr(Schema.String),
  bin: Schema.NullOr(Schema.String),
  ts: Schema.NullOr(Schema.String),
  prefillMs: Schema.optionalKey(Schema.NullOr(Schema.Number)),
  firstAnswerS: Schema.optionalKey(Schema.NullOr(Schema.Number)),
  sourceRef: Schema.optionalKey(Schema.NullOr(Schema.String)),
});

export type BenchmarkRun = typeof BenchmarkRunSchema.Type;

export const ChatTimingRunSchema = Schema.Struct({
  n: Schema.Number,
  model: Schema.String,
  load: Schema.String,
  reasoningEffort: Schema.NullOr(Schema.String),
  readyS: Schema.NullOr(Schema.Number),
  prefillS: Schema.NullOr(Schema.Number),
  firstReasoningS: Schema.NullOr(Schema.Number),
  firstAnswerOrToolS: Schema.NullOr(Schema.Number),
  wallS: Schema.NullOr(Schema.Number),
  promptTokens: Schema.NullOr(Schema.Number),
  newPromptTokens: Schema.NullOr(Schema.Number),
  completionTokens: Schema.NullOr(Schema.Number),
  decodeTps: Schema.NullOr(Schema.Number),
  prefillTps: Schema.NullOr(Schema.Number),
  atMs: Schema.NullOr(Schema.Number),
  sourceRef: Schema.String,
});

export type ChatTimingRun = typeof ChatTimingRunSchema.Type;

export const ActiveRowSchema = Schema.Struct({
  area: Schema.String,
  owner: Schema.String,
  doing: Schema.String,
  files: Schema.String,
  updated: Schema.String,
  isIdle: Schema.Boolean,
});

export type ActiveRow = typeof ActiveRowSchema.Type;

export const StateItemSchema = Schema.Struct({
  title: Schema.String,
  detail: Schema.String,
  text: Schema.String,
  rank: Schema.optionalKey(Schema.Number),
});

export type StateItem = typeof StateItemSchema.Type;

export const LatestKVSchema = Schema.Struct({
  label: Schema.String,
  value: Schema.String,
});

export const LiveStateSchema = Schema.Struct({
  updated: Schema.NullOr(Schema.String),
  latest: Schema.Struct({
    alias: Schema.NullOr(Schema.String),
    model: Schema.NullOr(Schema.String),
    engine: Schema.NullOr(Schema.String),
    measured: Schema.NullOr(Schema.String),
    targets: Schema.NullOr(Schema.String),
    items: Schema.Array(LatestKVSchema),
  }),
  activeNow: Schema.Array(ActiveRowSchema),
  recentLanded: Schema.Array(StateItemSchema),
  openQueue: Schema.Array(StateItemSchema),
});

export type LiveState = typeof LiveStateSchema.Type;

export const ColabCuPointSchema = Schema.Struct({
  t: Schema.Number,
  balance: Schema.Number,
  rate: Schema.NullOr(Schema.Number),
});

export const ColabSessionSchema = Schema.Struct({
  name: Schema.String,
  hardware: Schema.String,
  alive: Schema.Boolean,
  activeJob: Schema.NullOr(Schema.String),
  logTail: Schema.Array(Schema.String),
  jobStage: Schema.optionalKey(Schema.NullOr(Schema.String)),
  progressText: Schema.optionalKey(Schema.NullOr(Schema.String)),
  updatedAt: Schema.optionalKey(Schema.NullOr(Schema.String)),
});

export type ColabSession = typeof ColabSessionSchema.Type;

export const ColabTelemetrySchema = Schema.Struct({
  balance: Schema.NullOr(Schema.Number),
  rate: Schema.NullOr(Schema.Number),
  hoursLeft: Schema.NullOr(Schema.Number),
  sessions: Schema.Array(ColabSessionSchema),
  activeJobName: Schema.NullOr(Schema.String),
  logName: Schema.NullOr(Schema.String),
  logTail: Schema.Array(Schema.String),
  cuHistory: Schema.Array(ColabCuPointSchema),
  kld: Schema.Array(KldEntrySchema),
  error: Schema.NullOr(Schema.String),
});

export type ColabTelemetry = typeof ColabTelemetrySchema.Type;

export const VpsProcessSchema = Schema.Struct({
  pid: Schema.String,
  cpu: Schema.String,
  mem: Schema.String,
  etime: Schema.String,
  cmd: Schema.String,
});

export const VpsTelemetrySchema = Schema.Struct({
  reachable: Schema.Boolean,
  activeJobName: Schema.NullOr(Schema.String),
  step: Schema.String,
  diskFreeGb: Schema.NullOr(Schema.Number),
  diskTotalGb: Schema.NullOr(Schema.Number),
  modelsGb: Schema.NullOr(Schema.Number),
  ramTotalGb: Schema.NullOr(Schema.Number),
  ramAvailGb: Schema.NullOr(Schema.Number),
  loadavg: Schema.Array(Schema.Number),
  processes: Schema.Array(VpsProcessSchema),
  logTail: Schema.Array(Schema.String),
  results: Schema.Array(KldEntrySchema),
  error: Schema.NullOr(Schema.String),
});

export type VpsTelemetry = typeof VpsTelemetrySchema.Type;

export const GitCommitSchema = Schema.Struct({
  sha: Schema.String,
  date: Schema.String,
  author: Schema.String,
  subject: Schema.String,
});

export type GitCommit = typeof GitCommitSchema.Type;

export const GitBranchSchema = Schema.Struct({
  name: Schema.String,
  date: Schema.String,
  subject: Schema.String,
  head: Schema.Boolean,
});

export const CheckpointSchema = Schema.Struct({
  id: Schema.String,
  name: Schema.String,
  quant: Schema.String,
  backend: Schema.String,
  context: Schema.NullOr(Schema.Number),
  latest: Schema.Boolean,
  installed: Schema.Boolean,
});

export type Checkpoint = typeof CheckpointSchema.Type;

export const StepPartSchema = Schema.Struct({
  part: Schema.String,
  today: Schema.Number,
  floor: Schema.Number,
  lever: Schema.String,
});

export const LimitRowSchema = Schema.Struct({
  what: Schema.String,
  tps: Schema.Number,
  kind: Schema.String,
  note: Schema.String,
});

export const QuantRefRowSchema = Schema.Struct({
  quant: Schema.String,
  bpw: Schema.Number,
  sizeGb: Schema.Number,
  kld: Schema.Number,
  top1: Schema.Number,
  acc: Schema.Number,
  expertMib: Schema.Number,
  roofTps: Schema.Number,
});

export const MilestoneRowSchema = Schema.Struct({
  stage: Schema.String,
  coldToolS: Schema.Number,
  prefill15kS: Schema.Number,
  decodeTps: Schema.Number,
  quality: Schema.String,
});

export const EvalEntrySchema = Schema.Struct({
  label: Schema.String,
  summary: Schema.Record(Schema.String, Schema.Union([Schema.String, Schema.Number])),
});

export const FactsSchema = Schema.Struct({
  hardware: Schema.Struct({
    gpu: Schema.String,
    vramGb: Schema.Number,
    vramBwGbs: Schema.Number,
    cpu: Schema.String,
    ram: Schema.String,
    ramBwGbs: Schema.Number,
    pcieGbsMeasured: Schema.Number,
  }),
  latest: Schema.Struct({
    name: Schema.String,
    alias: Schema.String,
    baseQuant: Schema.String,
    engine: Schema.String,
    contextSlot: Schema.Number,
    vramExpertCacheGib: Schema.Number,
    coldLoadS: Schema.Number,
    prefill15kS: Schema.Number,
    prefill15kTps: Schema.Number,
    firstReasoningS: Schema.Number,
    firstToolS: Schema.Number,
    decodeTpsChat: Schema.String,
    decodeTpsEval40: Schema.Number,
    mtpAcceptPct: Schema.Number,
    quality40Task: Schema.String,
    milestones: Schema.Array(MilestoneRowSchema),
  }),
  model: Schema.Struct({
    name: Schema.String,
    paramsTotalB: Schema.Number,
    paramsActiveB: Schema.Number,
    ngramEmbeddingB: Schema.Number,
    layers: Schema.Number,
    layout: Schema.String,
    experts: Schema.Number,
    expertsActive: Schema.String,
    expertFfn: Schema.Number,
    hidden: Schema.Number,
    sparseAttentionBudgetTokens: Schema.Number,
  }),
  stepAnatomy: Schema.Array(StepPartSchema),
  limits: Schema.Array(LimitRowSchema),
  quantReference: Schema.Array(QuantRefRowSchema),
});

export type FactsData = typeof FactsSchema.Type;

export const TimeRangeSchema = Schema.Literals(["1h", "6h", "24h", "7d", "all"]);
export type TimeRange = typeof TimeRangeSchema.Type;

export const InFlightInferenceSchema = Schema.Struct({
  requestId: Schema.String,
  modelId: Schema.String,
  path: Schema.String,
  phase: Schema.String,
  loadKind: Schema.NullOr(Schema.String),
  startedAtMs: Schema.Number,
  elapsedMs: Schema.Number,
  promptTokens: Schema.NullOr(Schema.Number),
  genTokens: Schema.NullOr(Schema.Number),
  decodeTps: Schema.NullOr(Schema.Number),
  prefillTps: Schema.NullOr(Schema.Number),
  slotId: Schema.optionalKey(Schema.NullOr(Schema.Number)),
  cachedTokens: Schema.optionalKey(Schema.NullOr(Schema.Number)),
});

export type InFlightInference = typeof InFlightInferenceSchema.Type;

export const ConcurrencySlotSchema = Schema.Struct({
  slotId: Schema.Number,
  state: Schema.String,
  phase: Schema.NullOr(Schema.String),
  modelId: Schema.optionalKey(Schema.NullOr(Schema.String)),
  requestId: Schema.optionalKey(Schema.NullOr(Schema.String)),
  promptTokens: Schema.NullOr(Schema.Number),
  cachedTokens: Schema.NullOr(Schema.Number),
  genTokens: Schema.NullOr(Schema.Number),
  decodeTps: Schema.NullOr(Schema.Number),
  elapsedS: Schema.NullOr(Schema.Number),
});

export type ConcurrencySlot = typeof ConcurrencySlotSchema.Type;

export const RetryChainSummarySchema = Schema.Struct({
  tsMs: Schema.Number,
  modelId: Schema.String,
  retryCount: Schema.Number,
  retryWaitMs: Schema.Number,
  engineTtftMs: Schema.NullOr(Schema.Number),
  userPerceivedTtftMs: Schema.NullOr(Schema.Number),
  engineWallMs: Schema.NullOr(Schema.Number),
  userPerceivedWallMs: Schema.NullOr(Schema.Number),
  lastError: Schema.NullOr(Schema.String),
  statuses: Schema.Array(Schema.String),
});

export type RetryChainSummary = typeof RetryChainSummarySchema.Type;

export const ConcurrencyStateSchema = Schema.Struct({
  activeChats: Schema.Number,
  maxBatchSlots: Schema.Number,
  queuedChats: Schema.Number,
  parkedConversations: Schema.Number,
  parkedTokens: Schema.Number,
  parkedMib: Schema.Number,
  slots: Schema.Array(ConcurrencySlotSchema),
  recent503Count15m: Schema.Number,
  lastRetryChain: Schema.NullOr(RetryChainSummarySchema),
});

export type ConcurrencyState = typeof ConcurrencyStateSchema.Type;

export const InferenceEventSchema = Schema.Struct({
  id: Schema.String,
  tsMs: Schema.Number,
  modelId: Schema.String,
  source: Schema.String,
  status: Schema.String,
  promptTokens: Schema.NullOr(Schema.Number),
  genTokens: Schema.NullOr(Schema.Number),
  loadMs: Schema.NullOr(Schema.Number),
  prefillMs: Schema.NullOr(Schema.Number),
  firstReasoningMs: Schema.NullOr(Schema.Number),
  firstToolMs: Schema.NullOr(Schema.Number),
  decodeMs: Schema.NullOr(Schema.Number),
  decodeTps: Schema.NullOr(Schema.Number),
  prefillTps: Schema.NullOr(Schema.Number),
  mtpAccepted: Schema.NullOr(Schema.Number),
  mtpDrafted: Schema.NullOr(Schema.Number),
  wallMs: Schema.NullOr(Schema.Number),
  error: Schema.NullOr(Schema.String),
  retryCount: Schema.optionalKey(Schema.NullOr(Schema.Number)),
  retryWaitMs: Schema.optionalKey(Schema.NullOr(Schema.Number)),
  userPerceivedFirstReasoningMs: Schema.optionalKey(Schema.NullOr(Schema.Number)),
  userPerceivedWallMs: Schema.optionalKey(Schema.NullOr(Schema.Number)),
});

export type InferenceEvent = typeof InferenceEventSchema.Type;

export const AgentRunSchema = Schema.Struct({
  runId: Schema.String,
  tsMs: Schema.Number,
  host: Schema.String,
  kind: Schema.String,
  modelId: Schema.NullOr(Schema.String),
  stage: Schema.NullOr(Schema.String),
  status: Schema.String,
  scorePct: Schema.NullOr(Schema.Number),
  kldMean: Schema.NullOr(Schema.Number),
  sameTopP: Schema.NullOr(Schema.Number),
  decodeTps: Schema.NullOr(Schema.Number),
  prefillTps: Schema.NullOr(Schema.Number),
  cuUsed: Schema.NullOr(Schema.Number),
  artifactPath: Schema.NullOr(Schema.String),
  artifactSha256: Schema.NullOr(Schema.String),
  notes: Schema.NullOr(Schema.String),
  payloadJson: Schema.NullOr(Schema.String),
});

export type AgentRun = typeof AgentRunSchema.Type;

export const PcTelemetrySchema = Schema.Struct({
  gpu: GpuReadingSchema,
  ram: Schema.NullOr(RamReadingSchema),
  procs: Schema.Array(ProcEntrySchema),
  games: Schema.Array(Schema.String),
  runs: Schema.Array(BenchmarkRunSchema),
  chatTimings: Schema.optionalKey(Schema.Array(ChatTimingRunSchema)),
  inFlight: Schema.optionalKey(Schema.Array(InFlightInferenceSchema)),
  lastInference: Schema.optionalKey(Schema.NullOr(InferenceEventSchema)),
  concurrency: Schema.optionalKey(Schema.NullOr(ConcurrencyStateSchema)),
  kld: Schema.Array(KldEntrySchema),
  latestLog: Schema.NullOr(LatestLogSchema),
  recentLogs: Schema.Array(LogEntrySchema),
  error: Schema.NullOr(Schema.String),
});

export type PcTelemetry = typeof PcTelemetrySchema.Type;

export const ProjectTelemetrySchema = Schema.Struct({
  facts: FactsSchema,
  checkpoints: Schema.Array(CheckpointSchema),
  evals: Schema.Array(EvalEntrySchema),
  repo: Schema.String,
  branches: Schema.Array(GitBranchSchema),
  commits: Schema.Array(GitCommitSchema),
  dirtyFiles: Schema.Array(Schema.String),
  dirtyCount: Schema.Number,
});

export type ProjectTelemetry = typeof ProjectTelemetrySchema.Type;

export const SnapshotMetaSchema = Schema.Struct({
  source: Schema.Literals(["live-gateway", "d1-snapshot", "baseline"]),
  seq: Schema.Number,
  receivedAtMs: Schema.Number,
  updated: Schema.Record(Schema.String, Schema.String),
  updatedTs: Schema.optionalKey(Schema.Record(Schema.String, Schema.Number)),
  gatewayReachable: Schema.Boolean,
});

export const TelemetrySnapshotSchema = Schema.Struct({
  meta: SnapshotMetaSchema,
  liveState: LiveStateSchema,
  pc: PcTelemetrySchema,
  colab: ColabTelemetrySchema,
  vps: VpsTelemetrySchema,
  project: ProjectTelemetrySchema,
});

export type TelemetrySnapshot = typeof TelemetrySnapshotSchema.Type;

export const HistoryPointSchema = Schema.Struct({
  ts: Schema.Number,
  gpuUtil: Schema.NullOr(Schema.Number),
  gpuVramMib: Schema.NullOr(Schema.Number),
  gpuTempC: Schema.NullOr(Schema.Number),
  gpuPowerW: Schema.NullOr(Schema.Number),
  ramUsedGb: Schema.NullOr(Schema.Number),
  colabCu: Schema.NullOr(Schema.Number),
  colabRate: Schema.NullOr(Schema.Number),
  vpsLoad1m: Schema.NullOr(Schema.Number),
  vpsDiskFreeGb: Schema.NullOr(Schema.Number),
  latestDecodeTps: Schema.NullOr(Schema.Number),
});

export type HistoryPoint = typeof HistoryPointSchema.Type;

export const HistoryResponseSchema = Schema.Struct({
  points: Schema.Array(HistoryPointSchema),
  range: Schema.optionalKey(TimeRangeSchema),
  totalCount: Schema.optionalKey(Schema.Number),
  downsampled: Schema.optionalKey(Schema.Boolean),
});

export type HistoryResponse = typeof HistoryResponseSchema.Type;

export const InferenceResponseSchema = Schema.Struct({
  events: Schema.Array(InferenceEventSchema),
  latest: Schema.NullOr(InferenceEventSchema),
  range: TimeRangeSchema,
  totalCount: Schema.Number,
  downsampled: Schema.Boolean,
});

export type InferenceResponse = typeof InferenceResponseSchema.Type;

export const RunsResponseSchema = Schema.Struct({
  runs: Schema.Array(AgentRunSchema),
  totalCount: Schema.Number,
  range: TimeRangeSchema,
});

export type RunsResponse = typeof RunsResponseSchema.Type;

export const IngestPayloadSchema = Schema.Struct({
  snapshot: Schema.optionalKey(TelemetrySnapshotSchema),
  raw: Schema.optionalKey(Schema.Record(Schema.String, Schema.Unknown)),
  stateMd: Schema.optionalKey(Schema.String),
  pushedAtMs: Schema.optionalKey(Schema.Number),
  source: Schema.optionalKey(Schema.String),
});

export type IngestPayload = typeof IngestPayloadSchema.Type;
