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
  speaker_names?: Record<string, string>;
  cost?: MeetingCost;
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

export interface CallDetectedPayload {
  app_hint: string;
}

export interface TrayActionPayload {
  action: "start" | "stop" | "toggle_pause" | "toggle_overlay" | string;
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
