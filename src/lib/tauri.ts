import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type {
  AssignSpeakerResult,
  AudioLevel,
  DgStatusPayload,
  Meeting,
  MeetingCost,
  MeetingSummaryRow,
  OverlayHydratePayload,
  Segment,
  SegmentSpeakerUpdatedPayload,
  ServerHealth,
  ServerModelPayload,
  ServerReadyPayload,
  ServerStatusPayload,
  SettingsView,
  SpeakerProfile,
  SttModelsResponse,
  SttModelSwitchResult,
} from "./types";

export const api = {
  getSettings: () => invoke<SettingsView>("get_settings"),
  setApiKeys: (deepgram?: string, anthropic?: string) =>
    invoke<SettingsView>("set_api_keys", { deepgram, anthropic }),
  setServerConfig: (cfg: {
    sttProvider?: string;
    llmProvider?: string;
    serverUrl?: string;
    serverToken?: string;
    audioMode?: string;
  }) =>
    invoke<SettingsView>("set_server_config", {
      sttProvider: cfg.sttProvider,
      llmProvider: cfg.llmProvider,
      serverUrl: cfg.serverUrl,
      serverToken: cfg.serverToken,
      audioMode: cfg.audioMode,
    }),
  checkServerHealth: (serverUrl?: string, serverToken?: string) =>
    invoke<ServerHealth>("check_server_health", { serverUrl, serverToken }),
  listServerSttModels: () =>
    invoke<SttModelsResponse>("list_server_stt_models"),
  setSttModel: (preset: string) =>
    invoke<SttModelSwitchResult>("set_stt_model", { preset }),
  unloadServerGpu: () => invoke<ServerHealth>("unload_server_gpu"),
  setTranslateEnabled: (enabled: boolean) =>
    invoke<SettingsView>("set_translate_enabled", { enabled }),
  setOverlayMode: (mode: "off" | "dual" | "en") =>
    invoke<SettingsView>("set_overlay_mode", { mode }),
  setOverlayFontSize: (size: number) =>
    invoke<SettingsView>("set_overlay_font_size", { size }),
  setOverlayLocked: (locked: boolean) =>
    invoke<SettingsView>("set_overlay_locked", { locked }),
  resizeOverlay: (width: number, height: number) =>
    invoke<void>("resize_overlay", { width, height }),
  resetOverlayPosition: () => invoke<void>("reset_overlay_position"),
  setVocab: (words: string[]) => invoke<SettingsView>("set_vocab", { words }),
  setTargetLanguage: (language: string) =>
    invoke<SettingsView>("set_target_language", { language }),
  setSourceLanguage: (code: string) =>
    invoke<SettingsView>("set_source_language", { code }),
  setLlmProvider: (provider: "server" | "anthropic" | "openai") =>
    invoke<SettingsView>("set_llm_provider", { provider }),
  setOpenAIConfig: (cfg: {
    apiKey?: string;
    baseUrl?: string;
    model?: string;
  }) =>
    invoke<SettingsView>("set_openai_config", {
      apiKey: cfg.apiKey,
      baseUrl: cfg.baseUrl,
      model: cfg.model,
    }),
  saveOverlayGeometry: (x: number, y: number, w: number, h: number) =>
    invoke<void>("save_overlay_geometry", { x, y, w, h }),

  // Persistent speaker voiceprints
  listSpeakers: () => invoke<SpeakerProfile[]>("list_speakers"),
  enrollVoiceSample: (params: {
    name: string;
    isSelf: boolean;
    seconds?: number;
    targetProfileId?: string;
  }) =>
    invoke<SpeakerProfile>("enroll_voice_sample", {
      name: params.name,
      isSelf: params.isSelf,
      seconds: params.seconds,
      targetProfileId: params.targetProfileId,
    }),
  assignSegmentSpeaker: (params: {
    meetingId?: string;
    segmentId: string;
    targetProfileId?: string;
    newName?: string;
    isSelf?: boolean;
    applyToCluster: boolean;
    remember: boolean;
  }) =>
    invoke<AssignSpeakerResult>("assign_segment_speaker", {
      meetingId: params.meetingId,
      segmentId: params.segmentId,
      targetProfileId: params.targetProfileId,
      newName: params.newName,
      isSelf: params.isSelf,
      applyToCluster: params.applyToCluster,
      remember: params.remember,
    }),
  updateSpeakerProfile: (params: {
    speakerId: string;
    name?: string;
    color?: string;
    isSelf?: boolean;
  }) =>
    invoke<SpeakerProfile>("update_speaker_profile", {
      speakerId: params.speakerId,
      name: params.name,
      color: params.color,
      isSelf: params.isSelf,
    }),
  mergeSpeakerProfiles: (sourceId: string, targetId: string) =>
    invoke<SpeakerProfile>("merge_speaker_profiles", { sourceId, targetId }),
  deleteSpeakerProfile: (speakerId: string) =>
    invoke<void>("delete_speaker_profile", { speakerId }),

  // Meetings
  setMeetingNotes: (id: string | undefined, notes: string) =>
    invoke<void>("set_meeting_notes", { id, notes }),
  setMeetingTags: (id: string | undefined, tags: string[]) =>
    invoke<void>("set_meeting_tags", { id, tags }),
  startMeeting: (title?: string) => invoke<Meeting>("start_meeting", { title }),
  stopMeeting: () => invoke<Meeting>("stop_meeting"),
  setPaused: (paused: boolean) => invoke<boolean>("set_paused", { paused }),
  isPaused: () => invoke<boolean>("is_paused"),
  currentMeeting: () => invoke<Meeting | null>("current_meeting"),
  setMeetingTitle: (title: string) =>
    invoke<void>("set_meeting_title", { title }),
  listMeetings: () => invoke<MeetingSummaryRow[]>("list_meetings"),
  loadMeeting: (id: string) => invoke<Meeting>("load_meeting", { id }),
  deleteMeeting: (id: string) => invoke<void>("delete_meeting", { id }),
  renameMeeting: (id: string, title: string) =>
    invoke<void>("rename_meeting", { id, title }),
  mergeMeetings: (source: string, target: string) =>
    invoke<void>("merge_meetings", { source, target }),
  exportEnglishTranscript: (id?: string) =>
    invoke<string>("export_english_transcript", { id }),
  exportRawTranscriptFile: (id?: string) =>
    invoke<string>("export_raw_transcript_file", { id }),
  exportCleanedTranslatedTranscriptFile: (id?: string) =>
    invoke<string>("export_cleaned_translated_transcript_file", { id }),
  exportMeetingJson: (id?: string) =>
    invoke<string>("export_meeting_json", { id }),
  regenerateSummary: (id?: string) =>
    invoke<void>("regenerate_summary", { id }),
  askQuestion: (question: string, meetingId?: string) =>
    invoke<{ stream_id: string }>("ask_question", {
      question,
      meetingId,
    }),
};

export type EventHandlers = {
  "meeting:started": Meeting;
  "meeting:stopped": Meeting;
  "meeting:update": Meeting;
  "segment:pending": Segment;
  "segment:upsert": Segment;
  "segment:translated": { id: string; english: string | null; error?: string };
  "segment:retract": { id: string };
  "segment:speaker_updated": SegmentSpeakerUpdatedPayload;
  "summary:update": { summary: string; updated_at: string };
  "chat:user": { stream_id: string; question: string };
  "chat:delta": { stream_id: string; delta: string };
  "chat:done": { stream_id: string; answer: string };
  "chat:error": { stream_id: string; error: string };
  "dg:status": DgStatusPayload;
  "server:ready": ServerReadyPayload;
  "server:status": ServerStatusPayload;
  "server:model": ServerModelPayload;
  "overlay:mode": { mode: string };
  "overlay:settings": { font_size: number; locked: boolean };
  "overlay:target_language": { target_language: string };
  "overlay:hydrate": OverlayHydratePayload;
  "audio:level": AudioLevel;
  "cost:update": MeetingCost;
  "meeting:paused": { paused: boolean };
  error: { message: string };
};

export function on<K extends keyof EventHandlers>(
  event: K,
  handler: (payload: EventHandlers[K]) => void,
): Promise<UnlistenFn> {
  return listen<EventHandlers[K]>(event, (e) => handler(e.payload));
}
