import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type {
  AgentAskResult,
  AgentTraceStep,
  ArchiveRetention,
  ArchiveStats,
  AssignSpeakerResult,
  AudioLevel,
  AutoTitleResult,
  CalendarStatusResult,
  CallDetectedPayload,
  CallPreBriefPayload,
  ComputeMode,
  ContextFolderInfo,
  ContextPack,
  CopilotCliStatus,
  DgStatusPayload,
  DictationLevelPayload,
  DictationMode,
  DictationRecord,
  DictationStatePayload,
  DictationTrigger,
  FlagFlashPayload,
  HudOptionHeldPayload,
  HudRescueTogglePayload,
  LivePulse,
  LiveRescueMode,
  LiveRescueResult,
  McpClientConfig,
  McpConnectorPreset,
  McpConnectorTestResult,
  Meeting,
  MeetingAudioInfo,
  MeetingBeat,
  MeetingCost,
  MeetingSearchHit,
  MeetingSlide,
  MeetingSummaryRow,
  ModelOption,
  OverlayHydratePayload,
  PolishAppliedPayload,
  PolishStatus,
  Segment,
  SegmentSpeakerUpdatedPayload,
  SegmentUpdatedPayload,
  ServerHealth,
  ServerModelPayload,
  ServerReadyPayload,
  ServerStatusPayload,
  SettingsView,
  SilenceAlertPayload,
  SilenceCountdownPayload,
  SpeakerDossier,
  SpeakerProfile,
  SttModelsResponse,
  SttModelSwitchResult,
  SummarizeResult,
  SummaryRecord,
  SummaryTemplateId,
  SystemComputeStatus,
  TrayActionPayload,
  UnknownSpeakerCluster,
  UpcomingMeeting,
  VisualStatePayload,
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
  setV2Settings: (cfg: {
    computeMode?: ComputeMode;
    m5AcSynthesisEnabled?: boolean;
    localLlmPath?: string;
    localLlmModelPath?: string;
    archiveRetention?: ArchiveRetention;
    visualOcrEnabled?: boolean;
    audioOnlyDefault?: boolean;
    calendarEnabled?: boolean;
    silenceAutoStopMins?: number;
    overlaySharingHidden?: boolean;
  }) =>
    invoke<SettingsView>("set_v2_settings", {
      computeMode: cfg.computeMode,
      m5AcSynthesisEnabled: cfg.m5AcSynthesisEnabled,
      localLlmPath: cfg.localLlmPath,
      localLlmModelPath: cfg.localLlmModelPath,
      archiveRetention: cfg.archiveRetention,
      visualOcrEnabled: cfg.visualOcrEnabled,
      audioOnlyDefault: cfg.audioOnlyDefault,
      calendarEnabled: cfg.calendarEnabled,
      silenceAutoStopMins: cfg.silenceAutoStopMins,
      overlaySharingHidden: cfg.overlaySharingHidden,
    }),
  setMcpConfig: (cfg: { enabled: boolean; port?: number; rotateToken?: boolean }) =>
    invoke<SettingsView>("set_mcp_config", {
      enabled: cfg.enabled,
      port: cfg.port,
      rotateToken: cfg.rotateToken,
    }),
  getMcpClientConfig: () => invoke<McpClientConfig>("get_mcp_client_config"),
  setMeetingNoMcp: (id: string, noMcp: boolean) =>
    invoke<boolean>("set_meeting_no_mcp", { id, noMcp }),
  setMeetingAudioOnly: (audioOnly: boolean) =>
    invoke<boolean>("set_meeting_audio_only", { audioOnly }),
  setVisualOcrPaused: (paused: boolean) =>
    invoke<boolean>("set_visual_ocr_paused", { paused }),
  setOverlaySharingHidden: (hidden: boolean) =>
    invoke<SettingsView>("set_overlay_sharing_hidden", { hidden }),
  setOverlayRescueOpen: (open: boolean) =>
    invoke<boolean>("set_overlay_rescue_open", { open }),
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
  setCopilotSettings: (cfg: {
    autoTitle: boolean;
    autoSummarize: boolean;
    allowedLanguages: string[];
    silenceAlertMins: number;
    callDetectEnabled: boolean;
  }) =>
    invoke<SettingsView>("set_copilot_settings", {
      autoTitle: cfg.autoTitle,
      autoSummarize: cfg.autoSummarize,
      allowedLanguages: cfg.allowedLanguages,
      silenceAlertMins: cfg.silenceAlertMins,
      callDetectEnabled: cfg.callDetectEnabled,
    }),
  dismissCallAlert: () => invoke<void>("dismiss_call_alert"),

  // Live Pulse & Rescue
  requestLivePulse: (meetingId?: string) =>
    invoke<LivePulse>("request_live_pulse", { meetingId }),
  liveRescue: (params: {
    mode: LiveRescueMode;
    question?: string;
    meetingId?: string;
  }) =>
    invoke<LiveRescueResult>("live_rescue", {
      mode: params.mode,
      question: params.question,
      meetingId: params.meetingId,
    }),

  // Persistent speaker voiceprints & dossiers
  listSpeakers: () => invoke<SpeakerProfile[]>("list_speakers"),
  getSpeakerDossier: (params: { profileId?: string; name?: string }) =>
    invoke<SpeakerDossier>("get_speaker_dossier", {
      profileId: params.profileId,
      name: params.name,
    }),
  getUnknownSpeakerClusters: (id: string) =>
    invoke<UnknownSpeakerCluster[]>("get_unknown_speaker_clusters", { id }),
  undoLastSpeakerEdit: (meetingId: string) =>
    invoke<Meeting | null>("undo_last_speaker_edit", { meetingId }),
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
    scope?: "single" | "from_here" | "from_here_all" | "cluster";
  }) =>
    invoke<AssignSpeakerResult>("assign_segment_speaker", {
      meetingId: params.meetingId,
      segmentId: params.segmentId,
      targetProfileId: params.targetProfileId,
      newName: params.newName,
      isSelf: params.isSelf,
      applyToCluster: params.applyToCluster,
      remember: params.remember,
      scope: params.scope,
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
  reidentifyMeetingSpeakers: (id?: string) =>
    invoke<Meeting>("reidentify_meeting_speakers", { id }),
  enrollSelfFromMeeting: (id?: string, name?: string) =>
    invoke<SpeakerProfile>("enroll_self_from_meeting", { id, name }),

  // Meetings, Summaries, Beats, Slides & Audio Archive
  setMeetingNotes: (id: string | undefined, notes: string) =>
    invoke<void>("set_meeting_notes", { id, notes }),
  setMeetingTags: (id: string | undefined, tags: string[]) =>
    invoke<void>("set_meeting_tags", { id, tags }),
  startMeeting: (title?: string) => invoke<Meeting>("start_meeting", { title }),
  stopMeeting: () => invoke<Meeting>("stop_meeting"),
  setPaused: (paused: boolean) => invoke<boolean>("set_paused", { paused }),
  isPaused: () => invoke<boolean>("is_paused"),
  setMicMuted: (muted: boolean) => invoke<boolean>("set_mic_muted", { muted }),
  isMicMuted: () => invoke<boolean>("is_mic_muted"),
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
  getMeetingSummaries: (id: string) =>
    invoke<SummaryRecord[]>("get_meeting_summaries", { id }),
  getMeetingBeats: (id: string) =>
    invoke<MeetingBeat[]>("get_meeting_beats", { id }),
  getMeetingSlides: (id: string) =>
    invoke<MeetingSlide[]>("get_meeting_slides", { id }),
  deleteMeetingSlide: (meetingId: string, slideId: string) =>
    invoke<void>("delete_meeting_slide", { meetingId, slideId }),
  deleteAllMeetingSlides: (meetingId: string) =>
    invoke<{ deleted_count: number }>("delete_all_meeting_slides", { meetingId }),
  getMeetingAudioInfo: (id: string) =>
    invoke<MeetingAudioInfo>("get_meeting_audio_info", { id }),
  deleteMeetingAudio: (id: string) =>
    invoke<void>("delete_meeting_audio", { id }),
  wipeAllAudio: () => invoke<{ freed_bytes: number }>("wipe_all_audio"),
  getArchiveStats: () => invoke<ArchiveStats>("get_archive_stats"),

  // Post-call Polish
  enqueueMeetingPolish: (id: string, priority?: number) =>
    invoke<PolishStatus>("enqueue_meeting_polish", { id, priority }),
  cancelMeetingPolish: (id?: string) =>
    invoke<PolishStatus>("cancel_meeting_polish", { id }),
  getPolishStatus: (id?: string) =>
    invoke<PolishStatus>("get_polish_status", { id }),
  applyMeetingPolish: (id: string, applyText: boolean, applySpeakers: boolean) =>
    invoke<Meeting>("apply_meeting_polish", { id, applyText, applySpeakers }),

  // Export & Search
  exportEnglishTranscript: (id?: string) =>
    invoke<string>("export_english_transcript", { id }),
  exportRawTranscriptFile: (id?: string) =>
    invoke<string>("export_raw_transcript_file", { id }),
  exportCleanedTranslatedTranscriptFile: (id?: string) =>
    invoke<string>("export_cleaned_translated_transcript_file", { id }),
  exportMeetingJson: (id?: string) =>
    invoke<string>("export_meeting_json", { id }),
  exportMeetingMarkdown: (id?: string) =>
    invoke<string>("export_meeting_markdown", { id }),
  regenerateSummary: (id?: string) =>
    invoke<void>("regenerate_summary", { id }),
  summarize: (id?: string, template?: SummaryTemplateId | string) =>
    invoke<SummarizeResult>("summarize", { id, template }),
  updateSummaryText: (id: string | undefined, summary: string) =>
    invoke<void>("update_summary_text", { id, summary }),
  autoTitleMeeting: (id?: string) =>
    invoke<AutoTitleResult>("auto_title_meeting", { id }),
  searchMeetings: (query: string, speaker?: string) =>
    invoke<MeetingSearchHit[]>("search_meetings", {
      query,
      speaker: speaker || undefined,
    }),
  hybridSearchMeetings: (query: string, speaker?: string, limit?: number) =>
    invoke<MeetingSearchHit[]>("hybrid_search_meetings", {
      query,
      speaker: speaker || undefined,
      limit,
    }),
  reindexEmbeddings: () =>
    invoke<{ indexed_chunks: number; model: string }>("reindex_embeddings"),

  // Calendar & Compute Status
  getCalendarStatus: () => invoke<CalendarStatusResult>("get_calendar_status"),
  connectCalendar: () => invoke<CalendarStatusResult>("connect_calendar"),
  getUpcomingMeetings: (windowMins?: number) =>
    invoke<UpcomingMeeting[]>("get_upcoming_meetings", { windowMins }),
  getSystemComputeStatus: () =>
    invoke<SystemComputeStatus>("get_system_compute_status"),

  toggleSegmentBookmark: (meetingId: string | undefined, segmentId: string) =>
    invoke<boolean>("toggle_segment_bookmark", { meetingId, segmentId }),
  editSegmentText: (params: {
    meetingId?: string;
    segmentId: string;
    dutch: string;
    english?: string;
    addKeyword?: string;
  }) =>
    invoke<Segment>("edit_segment_text", {
      meetingId: params.meetingId,
      segmentId: params.segmentId,
      dutch: params.dutch,
      english: params.english,
      addKeyword: params.addKeyword,
    }),
  askQuestion: (question: string, meetingId?: string) =>
    invoke<{ stream_id: string }>("ask_question", {
      question,
      meetingId,
    }),

  // v2.1 Personal Agent, Model Picker & Context Connectors
  setAgentSettings: (cfg: {
    llmLiveProvider?: string;
    agentProvider?: string;
    agentModel?: string;
    copilotHost?: string;
  }) =>
    invoke<SettingsView>("set_agent_settings", {
      llmLiveProvider: cfg.llmLiveProvider,
      agentProvider: cfg.agentProvider,
      agentModel: cfg.agentModel,
      copilotHost: cfg.copilotHost,
    }),
  fetchAgentModels: (cfg?: {
    provider?: string;
    baseUrl?: string;
    apiKey?: string;
    copilotHost?: string;
  }) =>
    invoke<ModelOption[]>("fetch_agent_models", {
      provider: cfg?.provider,
      baseUrl: cfg?.baseUrl,
      apiKey: cfg?.apiKey,
      copilotHost: cfg?.copilotHost,
    }),
  checkCopilotCliStatus: (host?: string) =>
    invoke<CopilotCliStatus>("check_copilot_cli_status", { host }),
  agentAsk: (params: {
    question: string;
    mode?: string;
    meetingId?: string;
  }) =>
    invoke<AgentAskResult>("agent_ask", {
      question: params.question,
      mode: params.mode,
      meetingId: params.meetingId,
    }),
  setMeetingPrivacyFlags: (params: {
    id: string;
    noExternalLlm?: boolean;
    noExternalContext?: boolean;
    noMcp?: boolean;
  }) =>
    invoke<{
      no_external_llm: boolean;
      no_external_context: boolean;
      no_mcp: boolean;
    }>("set_meeting_privacy_flags", {
      id: params.id,
      noExternalLlm: params.noExternalLlm,
      noExternalContext: params.noExternalContext,
      noMcp: params.noMcp,
    }),
  upsertMcpConnector: (cfg: {
    id?: string;
    name: string;
    kind: "http" | "stdio" | string;
    preset: McpConnectorPreset | string;
    urlOrCmd: string;
    args?: string[];
    authToken?: string;
    enabled: boolean;
  }) =>
    invoke<SettingsView>("upsert_mcp_connector", {
      id: cfg.id,
      name: cfg.name,
      kind: cfg.kind,
      preset: cfg.preset,
      urlOrCmd: cfg.urlOrCmd,
      args: cfg.args,
      authToken: cfg.authToken,
      enabled: cfg.enabled,
    }),
  deleteMcpConnector: (id: string) =>
    invoke<SettingsView>("delete_mcp_connector", { id }),
  testMcpConnector: (id: string) =>
    invoke<McpConnectorTestResult>("test_mcp_connector", { id }),
  addContextFolder: (path: string) =>
    invoke<ContextFolderInfo>("add_context_folder", { path }),
  removeContextFolder: (path: string) =>
    invoke<SettingsView>("remove_context_folder", { path }),
  getContextFolders: () =>
    invoke<ContextFolderInfo[]>("get_context_folders"),
  reindexContextFolders: () =>
    invoke<{ doc_count: number; chunk_count: number }>("reindex_context_folders"),
  getContextPack: (meetingId: string) =>
    invoke<ContextPack | null>("get_context_pack", { meetingId }),
  buildContextPack: (meetingId?: string) =>
    invoke<ContextPack>("build_context_pack", { meetingId }),

  // v2.2 Dutchie Flow (system-wide dictation)
  setDictationSettings: (cfg: {
    enabled?: boolean;
    mode?: DictationMode;
    trigger?: DictationTrigger;
    autoPaste?: boolean;
    instantCpu?: boolean;
    soundEnabled?: boolean;
  }) =>
    invoke<SettingsView>("set_dictation_settings", {
      enabled: cfg.enabled,
      mode: cfg.mode,
      trigger: cfg.trigger,
      autoPaste: cfg.autoPaste,
      instantCpu: cfg.instantCpu,
      soundEnabled: cfg.soundEnabled,
    }),
  getAccessibilityStatus: () =>
    invoke<{ trusted: boolean }>("get_accessibility_status"),
  requestAccessibilityAccess: () =>
    invoke<{ trusted: boolean }>("request_accessibility_access"),
  openAccessibilitySettings: () =>
    invoke<void>("open_accessibility_settings"),
  toggleDictation: (mode?: DictationMode) =>
    invoke<{ phase: string }>("toggle_dictation", { mode }),
  stopDictation: () => invoke<void>("stop_dictation"),
  cancelDictation: () => invoke<void>("cancel_dictation"),
  getDictationState: () =>
    invoke<DictationStatePayload>("get_dictation_state"),
  listDictations: (limit?: number) =>
    invoke<DictationRecord[]>("list_dictations", { limit }),
  copyDictation: (id: string) => invoke<string>("copy_dictation", { id }),
  deleteDictation: (id: string) => invoke<void>("delete_dictation", { id }),
  clearDictations: () => invoke<void>("clear_dictations"),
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
  "segment:updated": SegmentUpdatedPayload;
  "agent:trace": AgentTraceStep;
  "context:pack_ready": ContextPack;
  "summary:update": {
    meeting_id?: string;
    summary: string;
    updated_at: string;
    template?: string | null;
  };
  "meeting:silence_alert": SilenceAlertPayload;
  "meeting:silence_countdown": SilenceCountdownPayload;
  "meeting:visual_state": VisualStatePayload;
  "meeting:flag_flash": FlagFlashPayload;
  "meeting:polish_applied": PolishAppliedPayload;
  "call:detected": CallDetectedPayload;
  "call:pre_brief": CallPreBriefPayload;
  "tray:action": TrayActionPayload;
  "live:pulse": LivePulse;
  "slide:captured": MeetingSlide;
  "slide:deleted": { meeting_id: string; slide_id: string };
  "slides:cleared": { meeting_id: string };
  "dictation:state": DictationStatePayload;
  "dictation:level": DictationLevelPayload;
  "dictation:result": DictationRecord;
  "polish:status": PolishStatus;
  "hud:rescue_toggle": HudRescueTogglePayload;
  "hud:option_held": HudOptionHeldPayload;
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
  "meeting:mic_muted": { muted: boolean };
  error: { message: string };
};

export function on<K extends keyof EventHandlers>(
  event: K,
  handler: (payload: EventHandlers[K]) => void,
): Promise<UnlistenFn> {
  return listen<EventHandlers[K]>(event, (e) => handler(e.payload));
}
