export interface Segment {
  id: string;
  started_at: string;
  dutch: string;
  english?: string | null;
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
  is_final: boolean;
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

export interface Meeting {
  id: string;
  title: string;
  started_at: string;
  ended_at?: string | null;
  segments: Segment[];
  summary?: string | null;
  summary_updated_at?: string | null;
  chat: ChatMessage[];
  notes?: string;
  tags?: string[];
  speaker_names?: Record<string, string>;
  cost?: MeetingCost;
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
  llm_provider: "server" | "anthropic" | "openai" | string;
  server_url: string;
  server_token_set: boolean;
  audio_mode: "call" | "room" | string;
  openai_set: boolean;
  openai_base_url: string;
  openai_model: string;
  is_fully_private: boolean;
  ready_to_start: boolean;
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
  stt_model: string;
  llm_model: string;
  gpu: string;
  known_speakers: number;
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
