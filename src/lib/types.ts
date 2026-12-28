export interface Segment {
  id: string;
  started_at: string;
  dutch: string;
  english?: string | null;
  translation_error?: boolean;
  speaker?: string | null;
  speaker_id?: number | null;
  speaker_profile_id?: string | null;
  speaker_cluster_id?: string | null;
  speaker_color?: string | null;
  speaker_confidence?: number | null;
  channel?: string | null;
  language?: string | null;
  is_self?: boolean;
  stable_text?: string | null;
  stt_ms?: number | null;
  is_final: boolean;
  bookmarked?: boolean;
  // v2.0 additive fields
  user_edited?: boolean;
  manual_speaker_lock?: boolean;
  offset_ms?: number | null;
  revision?: "draft" | "polished" | null;
}

export type McpConnectorPreset = "custom" | "m365_web" | "slack" | "notion" | "linear";

export interface McpConnectorConfig {
  id: string;
  name: string;
  kind: "http" | "stdio" | string;
  preset: McpConnectorPreset | string;
  url_or_cmd: string;
  args: string[];
  enabled: boolean;
  auth_token_set: boolean;
}

export interface ModelOption {
  id: string;
  label: string;
  owned_by?: string | null;
  tier?: "fast" | "reasoning" | "general" | string | null;
}

export interface CopilotCliStatus {
  installed: boolean;
  bin_path: string;
  version?: string | null;
  host: string;
  authenticated: boolean;
  detail?: string | null;
}

export interface AgentTraceStep {
  run_id: string;
  step: number;
  tool: string;
  source: string;
  status: "running" | "ok" | "blocked" | "error" | string;
  summary: string;
  ms: number;
}

export interface AgentCitation {
  source: string;
  title: string;
  ref_id?: string | null;
  snippet: string;
}

export interface AgentAskResult {
  run_id: string;
  answer: string;
  cited_segment_ids: string[];
  citations: AgentCitation[];
  trace: AgentTraceStep[];
  model: string;
  provider: string;
  latency_ms: number;
}

export interface McpConnectorTestResult {
  ok: boolean;
  connector_id: string;
  server_name?: string | null;
  read_only_tools: string[];
  blocked_write_tools: string[];
  error?: string | null;
}

export interface ContextFolderInfo {
  path: string;
  doc_count: number;
  chunk_count: number;
  last_indexed_at?: string | null;
}

export interface ContextPack {
  meeting_id: string;
  terms: string[];
  people: string[];
  brief_md: string;
  sources: AgentCitation[];
  created_at: string;
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  at: string;
}

export interface MeetingCost {
  deepgram_audio_secs: number;
  anthropic_input_tokens: number;
  anthropic_output_tokens: number;
  anthropic_cache_read_tokens: number;
}

export type SummaryTemplateId =
  | "executive"
  | "actions"
  | "one_on_one"
  | "technical"
  | "followup_email";

export interface SummaryRecord {
  template: string;
  summary: string;
  updated_at: string;
}

export interface MeetingBeat {
  id: string;
  meeting_id: string;
  title: string;
  summary: string;
  start_ms: number;
  cited_segment_ids: string[];
}

export interface MeetingSlide {
  id: string;
  meeting_id: string;
  offset_ms: number;
  captured_at: string;
  app_bundle: string;
  window_title: string;
  text: string;
  terms: string[];
  thumb_path: string;
  thumb_url: string;
}

export interface Meeting {
  id: string;
  title: string;
  started_at: string;
  ended_at?: string | null;
  segments: Segment[];
  summary?: string | null;
  summary_updated_at?: string | null;
  summary_template?: SummaryTemplateId | string | null;
  title_edited?: boolean;
  chat: ChatMessage[];
  notes?: string;
  tags?: string[];
  cost?: MeetingCost;
  // v2.0 additive fields
  no_mcp?: boolean;
  has_audio?: boolean;
  audio_duration_ms?: number | null;
  polish_state?: string | null;
  beats?: MeetingBeat[];
  calendar_event_id?: string | null;
  attendees?: string[];
  summaries_by_template?: Record<string, SummaryRecord>;
  // v2.1 additive fields
  no_external_llm?: boolean;
  no_external_context?: boolean;
}

export interface IdiomNote {
  term: string;
  explanation: string;
  seg_id: string | null;
  seg_alias: string;
}

export interface LivePulse {
  meeting_id: string;
  now_topic: string;
  rolling_2m_digest: string;
  open_question_for_me: string | null;
  idiom_notes: IdiomNote[];
  cited_segment_ids: string[];
  updated_at: string;
  source: "server" | "local" | "fallback" | string;
}

export type LiveRescueMode = "catch_up" | "explain_last" | "draft_reply" | "ask";

export interface LiveRescueResult {
  mode: LiveRescueMode | string;
  answer: string;
  cited_segment_ids: string[];
  source_segment_id: string | null;
  source: "server" | "local" | "cloud" | string;
  latency_ms: number;
}

export interface PolishStatus {
  meeting_id: string | null;
  state:
    | "idle"
    | "queued"
    | "running"
    | "preempted"
    | "completed"
    | "deferred"
    | "error"
    | string;
  engine?: string | null;
  detail?: string | null;
  progress_pct?: number | null;
  reason?: string | null;
  queued_count: number;
}

export interface PolishAppliedPayload {
  meeting_id: string;
  clusters: UnknownSpeakerCluster[];
  beats: MeetingBeat[];
}

export interface UnknownSpeakerCluster {
  cluster_id: string;
  suggested_name?: string | null;
  segment_count: number;
  total_ms: number;
  sample_segment_ids: string[];
  sample_text: string;
  speaker_confidence?: number | null;
}

export interface DossierRecentMeeting {
  meeting_id: string;
  title: string;
  started_at: string;
  snippet: string;
}

export interface SpeakerDossier {
  profile_id?: string | null;
  name: string;
  meeting_count: number;
  last_seen_at?: string | null;
  recent_meetings: DossierRecentMeeting[];
  open_items: string[];
}

export interface MeetingAudioInfo {
  exists: boolean;
  path?: string | null;
  url?: string | null;
  duration_ms?: number | null;
  size_bytes: number;
  retention: ArchiveRetention | string;
}

export type ComputeMode = "auto" | "server" | "local";
export type ArchiveRetention = "off" | "after_polish" | "7d" | "30d" | "forever";

export interface SystemComputeStatus {
  compute_mode: ComputeMode | string;
  ac_power: boolean;
  available_ram_mb: number;
  thermal_state: string;
  local_llm_detected: boolean;
  local_llm_bin: string;
  server_reachable: boolean;
  active_route: string;
}

export interface ArchiveStats {
  total_bytes: number;
  file_count: number;
  retention: ArchiveRetention | string;
}

export interface McpClientConfig {
  url: string;
  token: string;
  port: number;
  running: boolean;
  claude_json: string;
  cursor_json: string;
}

export interface UpcomingMeeting {
  id: string;
  title: string;
  starts_at: string;
  ends_at: string;
  attendees: string[];
  meeting_url?: string | null;
  notes_hint?: string | null;
}

export interface CalendarStatusResult {
  status: string;
  enabled: boolean;
  upcoming?: UpcomingMeeting[];
}

export interface SttModelInfo {
  id: string;
  label: string;
  tier: string; // "ultra-fast" | "balanced" | "max-accuracy"
  backend: string; // "onnx-cpu" | "faster-whisper-cuda"
  model_name: string;
  vram_mib_est: number;
  latency_est: string;
  languages: string;
  description: string;
  supports_keywords: boolean;
  cached: boolean;
  recommended: boolean;
}

export interface SttModelsResponse {
  active_preset: string;
  stt_loaded: boolean;
  models: SttModelInfo[];
}

export interface SttModelSwitchResult {
  ok: boolean;
  preset: string;
  model: string;
  gpu_state?: string;
  reloaded?: boolean;
  settings?: SettingsView;
}

export interface SettingsView {
  deepgram_set: boolean;
  anthropic_set: boolean;
  translate: boolean;
  overlay_mode: string; // "off" | "dual" | "en"
  overlay_font_size: number;
  overlay_locked: boolean;
  keywords: string[];
  target_language: string;
  source_language: string;
  stt_provider: "server" | "deepgram" | string;
  stt_model?: string;
  llm_provider: "server" | "anthropic" | "openai" | string;
  server_url: string;
  server_token_set: boolean;
  audio_mode: "call" | "room" | string;
  openai_set: boolean;
  openai_base_url: string;
  openai_model: string;
  is_fully_private: boolean;
  ready_to_start: boolean;
  auto_title: boolean;
  auto_summarize: boolean;
  allowed_languages: string[];
  silence_alert_mins: number;
  call_detect_enabled: boolean;
  // v2.0 additive fields
  compute_mode?: ComputeMode;
  m5_ac_synthesis_enabled?: boolean;
  local_llm_path?: string;
  local_llm_model_path?: string;
  archive_retention?: ArchiveRetention;
  visual_ocr_enabled?: boolean;
  audio_only_default?: boolean;
  calendar_enabled?: boolean;
  mcp_enabled?: boolean;
  mcp_port?: number;
  mcp_token_set?: boolean;
  silence_auto_stop_mins?: number;
  overlay_sharing_hidden?: boolean;
  // v2.1 additive fields
  llm_live_provider?: "server" | "openai" | "anthropic" | string;
  agent_provider?: "server" | "openai" | "copilot_sdk" | "anthropic" | string;
  agent_model?: string;
  copilot_host?: string;
  context_folders?: string[];
  mcp_connectors?: McpConnectorConfig[];
  // v2.2 Dutchie Flow dictation fields
  dictation_enabled?: boolean;
  dictation_mode?: DictationMode;
  dictation_trigger?: DictationTrigger;
  dictation_auto_paste?: boolean;
  dictation_instant_cpu?: boolean;
  dictation_sound_enabled?: boolean;
  accessibility_trusted?: boolean;
}

export type DictationMode = "clean" | "raw" | "translate";
export type DictationTrigger = "right_option" | "hotkey" | "both";
export type DictationPhase = "idle" | "listening" | "polishing" | "pasted" | "copied" | "error";

export interface DictationRecord {
  id: string;
  created_at: string;
  mode: DictationMode | string;
  raw_text: string;
  text: string;
  language?: string | null;
  app_name: string;
  app_bundle: string;
  duration_ms: number;
  latency_ms: number;
  pasted: boolean;
  during_meeting: boolean;
  stt_engine: string;
}

export interface DictationStatePayload {
  phase: DictationPhase;
  mode: DictationMode | string;
  trigger: DictationTrigger | string;
  during_meeting: boolean;
  text?: string | null;
  error?: string | null;
  accessibility_trusted: boolean;
}

export interface DictationLevelPayload {
  level: number;
}

export interface GpuInfo {
  name: string;
  vram_used_mib: number;
  vram_total_mib: number;
  utilization_pct: number;
  temp_c: number;
}

export interface ServerHealth {
  ok: boolean;
  version: string;
  gpu_state?: "active" | "sleeping" | string;
  stt_loaded?: boolean;
  stt_loading?: boolean;
  stt_preset?: string;
  available_stt_models?: SttModelInfo[];
  llm_loaded?: boolean;
  idle_unload_s?: number;
  stt_model: string;
  stt_device: string;
  speaker_model?: string;
  llm_ok: boolean;
  llm_model: string;
  gpu?: GpuInfo | null;
  speakers_count: number;
  active_sessions: number;
  latency_ms: number;
}

export interface ServerReadyPayload {
  stt_preset?: string;
  stt_model: string;
  stt_loaded?: boolean;
  llm_model: string;
  gpu: string;
  known_speakers: number;
}

export type ServerStatusState =
  | "waking"
  | "downloading"
  | "ready"
  | "sleeping"
  | "reconnecting"
  | "connected"
  | "error";

export interface ServerStatusPayload {
  state: ServerStatusState | string;
  stt_preset?: string | null;
  stt_model?: string | null;
  stt_ms?: number | null;
  detail?: string | null;
}

export interface ServerModelPayload {
  preset: string;
  model: string;
}

export interface SegmentSpeakerUpdatedPayload {
  segment_ids: string[];
  speaker: string;
  speaker_profile_id?: string | null;
  speaker_cluster_id?: string | null;
  speaker_color?: string | null;
  speaker_confidence?: number | null;
  is_self: boolean;
}

export interface OverlayHydratePayload {
  segments: Segment[];
  running: boolean;
  paused: boolean;
  mode: string;
  target_language: string;
  is_private: boolean;
}

export interface SpeakerProfile {
  id: string;
  name: string;
  color: string;
  is_self: boolean;
  sample_count: number;
  created_at: string;
  last_seen_at: string;
}

export interface AssignSpeakerResult {
  profile_id?: string | null;
  name: string;
  color: string;
  is_self: boolean;
  learned_samples: number;
  updated_count: number;
}

export interface MeetingSummaryRow {
  id: string;
  title: string;
  started_at: string;
  ended_at?: string | null;
  segment_count: number;
  tags?: string[];
  speakers: string[];
  has_bookmarks: boolean;
  // v2.0 additive fields
  duration_ms?: number | null;
  has_audio?: boolean;
  has_slides?: boolean;
  no_mcp?: boolean;
  polish_state?: string | null;
  dominant_languages?: string[];
  // v2.1 additive fields
  no_external_llm?: boolean;
  no_external_context?: boolean;
}

export interface MeetingSearchHit {
  meeting_id: string;
  title: string;
  started_at: string;
  tags: string[];
  speakers: string[];
  matched_segment_id: string | null;
  matched_speaker: string | null;
  snippet: string;
  match_count: number;
  // v2.0 additive fields
  score?: number;
  match_source?: "transcript" | "notes" | "summary" | "slide" | "semantic" | "title" | string;
  offset_ms?: number | null;
}

export interface AutoTitleResult {
  id: string;
  title: string;
  tags: string[];
}

export interface SummarizeResult {
  summary: string;
  updated_at: string;
  template: SummaryTemplateId | string;
}

export interface SegmentUpdatedPayload {
  meeting_id: string;
  segment: Segment;
}

export interface SilenceAlertPayload {
  silent_secs: number;
}

export interface SilenceCountdownPayload {
  silent_secs: number;
  stopping_in_secs: number;
  cancelled?: boolean;
}

export interface CallDetectedPayload {
  app_hint: string;
  meeting_title?: string | null;
  attendees?: string[] | null;
}

export interface CallPreBriefPayload {
  meeting: UpcomingMeeting;
  bullets: string[];
  attendees_known: string[];
}

export interface HudRescueTogglePayload {
  open: boolean;
  initial_mode?: LiveRescueMode | string | null;
}

export interface HudOptionHeldPayload {
  held: boolean;
}

export interface VisualStatePayload {
  capturing: boolean;
  reason: string;
}

export interface FlagFlashPayload {
  segment_id?: string | null;
  at: string;
}

export interface TrayActionPayload {
  action: "start" | "stop" | "toggle_pause" | "toggle_overlay" | "catch_up" | "flag" | string;
}

export type DgStatus = "connected" | "reconnecting" | "disconnected";

export interface DgStatusPayload {
  status: DgStatus;
  attempt?: number;
  retry_in_ms?: number;
}

export interface AudioLevel {
  mic: number; // 0..1
  sys: number; // 0..1
}
