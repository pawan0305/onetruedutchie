import { useEffect, useMemo, useState } from "react";
import { api } from "../lib/tauri";
import {
  ALLOWED_LANG_CHIPS,
  LANG_OPTIONS,
  SOURCE_LANG_OPTIONS,
} from "../lib/lang";
import { formatBytes } from "../lib/format";
import {
  DEFAULT_STT_MODELS,
  DEFAULT_STT_PRESET_ID,
  tierMeta,
} from "../lib/models";
import type {
  ArchiveRetention,
  ArchiveStats,
  ComputeMode,
  DictationMode,
  DictationTrigger,
  McpClientConfig,
  ServerHealth,
  SettingsView,
  SttModelInfo,
  SttModelsResponse,
  SystemComputeStatus,
} from "../lib/types";
import { AgentSettingsSection } from "./AgentSettingsSection";
import {
  CalendarIcon,
  CheckIcon,
  ChevronDownIcon,
  ChevronRightIcon,
  CloseIcon,
  CopyIcon,
  ResetPosIcon,
  ShieldIcon,
  TrashIcon,
} from "./Icons";

interface Props {
  settings: SettingsView | null;
  serverHealth: ServerHealth | null;
  meetingRunning?: boolean;
  onSettingsChanged: (s: SettingsView) => void;
  onServerHealthChanged: (h: ServerHealth | null) => void;
  onClose: () => void;
  onError: (msg: string) => void;
}

type Tab = "general" | "languages" | "privacy";

const COMPUTE_MODES: { id: ComputeMode; label: string; desc: string }[] = [
  {
    id: "auto",
    label: "Automatic",
    desc: "Uses your server for live calls and Apple Silicon when plugged in.",
  },
  {
    id: "server",
    label: "Server Only",
    desc: "Zero Mac battery drain — all AI runs on your private GPU server.",
  },
  {
    id: "local",
    label: "On-Device",
    desc: "Offline-friendly processing directly on this Mac.",
  },
];

const RETENTION_OPTIONS: { id: ArchiveRetention; label: string }[] = [
  { id: "off", label: "Off" },
  { id: "after_polish", label: "Delete after polish" },
  { id: "7d", label: "7 days" },
  { id: "30d", label: "30 days" },
  { id: "forever", label: "Keep" },
];

const SILENCE_AUTO_STOP = [
  { mins: 0, label: "Off" },
  { mins: 10, label: "10m" },
  { mins: 15, label: "15m" },
  { mins: 20, label: "20m" },
  { mins: 30, label: "30m" },
];

export function SettingsModal({
  settings,
  serverHealth,
  meetingRunning = false,
  onSettingsChanged,
  onServerHealthChanged,
  onClose,
  onError,
}: Props) {
  const [tab, setTab] = useState<Tab>("general");
  const [notice, setNotice] = useState<string | null>(null);
  const [diagnosticsOpen, setDiagnosticsOpen] = useState(false);
  const [cloudOpen, setCloudOpen] = useState(false);

  // Server & provider state
  const [serverUrl, setServerUrl] = useState(settings?.server_url || "");
  const [serverToken, setServerToken] = useState("");
  const [sttProvider, setSttProvider] = useState(settings?.stt_provider || "server");
  const [llmProvider, setLlmProvider] = useState(settings?.llm_provider || "server");
  const [localLlmPath, setLocalLlmPath] = useState(settings?.local_llm_path || "");
  const [localLlmModelPath, setLocalLlmModelPath] = useState(settings?.local_llm_model_path || "");
  const [testing, setTesting] = useState(false);
  const [savingServer, setSavingServer] = useState(false);
  const [unloading, setUnloading] = useState(false);

  // Models, compute & archive stats
  const [modelsResp, setModelsResp] = useState<SttModelsResponse | null>(null);
  const [switchingModelId, setSwitchingModelId] = useState<string | null>(null);
  const [computeStatus, setComputeStatus] = useState<SystemComputeStatus | null>(null);
  const [archiveStats, setArchiveStats] = useState<ArchiveStats | null>(null);
  const [mcpConfig, setMcpConfig] = useState<McpClientConfig | null>(null);
  const [wipingArmed, setWipingArmed] = useState(false);

  // Languages & vocab
  const [sourceLang, setSourceLang] = useState(settings?.source_language || "multi");
  const [targetLang, setTargetLang] = useState(settings?.target_language || "English");
  const [allowedLanguages, setAllowedLanguages] = useState<string[]>(
    settings?.allowed_languages ?? ["nl", "en"],
  );
  const [newTerm, setNewTerm] = useState("");

  // Cloud fallback
  const [dgKey, setDgKey] = useState("");
  const [anKey, setAnKey] = useState("");
  const [openaiKey, setOpenaiKey] = useState("");
  const [openaiBase, setOpenaiBase] = useState(settings?.openai_base_url || "");
  const [openaiModel, setOpenaiModel] = useState(settings?.openai_model || "");
  const [axTrusted, setAxTrusted] = useState<boolean>(
    Boolean(settings?.accessibility_trusted),
  );

  const flash = (msg: string) => {
    setNotice(msg);
    window.setTimeout(() => setNotice((cur) => (cur === msg ? null : cur)), 2800);
  };

  useEffect(() => {
    const refreshAx = () => {
      api.getAccessibilityStatus().then((r) => setAxTrusted(r.trusted)).catch(() => {});
    };
    refreshAx();
    window.addEventListener("focus", refreshAx);
    return () => window.removeEventListener("focus", refreshAx);
  }, []);

  const updateDictation = async (
    patch: Parameters<typeof api.setDictationSettings>[0],
    msg?: string,
  ) => {
    try {
      const next = await api.setDictationSettings(patch);
      onSettingsChanged(next);
      if (typeof next.accessibility_trusted === "boolean") {
        setAxTrusted(next.accessibility_trusted);
      }
      if (msg) flash(msg);
    } catch (err) {
      onError(`dictation: ${err}`);
    }
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  useEffect(() => {
    api.getSystemComputeStatus().then(setComputeStatus).catch(() => {});
    api.getArchiveStats().then(setArchiveStats).catch(() => {});
    api.getMcpClientConfig().then(setMcpConfig).catch(() => {});
    if (settings?.server_url) {
      api.listServerSttModels().then(setModelsResp).catch(() => {});
      api.checkServerHealth().then(onServerHealthChanged).catch(() => {});
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [settings?.server_url]);

  const modelList = useMemo<SttModelInfo[]>(() => {
    if (modelsResp?.models?.length) return modelsResp.models;
    if (serverHealth?.available_stt_models?.length) return serverHealth.available_stt_models;
    return DEFAULT_STT_MODELS;
  }, [modelsResp, serverHealth?.available_stt_models]);

  const activePresetId =
    settings?.stt_model ||
    modelsResp?.active_preset ||
    serverHealth?.stt_preset ||
    DEFAULT_STT_PRESET_ID;

  const updateV2 = async (patch: Parameters<typeof api.setV2Settings>[0], msg?: string) => {
    try {
      const next = await api.setV2Settings(patch);
      onSettingsChanged(next);
      if (msg) flash(msg);
      api.getSystemComputeStatus().then(setComputeStatus).catch(() => {});
    } catch (err) {
      onError(`settings: ${err}`);
    }
  };

  const selectModel = async (m: SttModelInfo) => {
    if (switchingModelId || m.id === activePresetId) return;
    setSwitchingModelId(m.id);
    try {
      const res = await api.setSttModel(m.id);
      if (res.settings) onSettingsChanged(res.settings);
      else onSettingsChanged(await api.getSettings());
      api.listServerSttModels().then(setModelsResp).catch(() => {});
      api.checkServerHealth().then(onServerHealthChanged).catch(() => {});
      flash(`Switched to ${m.label}`);
    } catch (err) {
      onError(`model switch: ${err}`);
    } finally {
      setSwitchingModelId(null);
    }
  };

  const toggleMcp = async (enabled: boolean, rotateToken = false) => {
    try {
      const next = await api.setMcpConfig({
        enabled,
        port: settings?.mcp_port ?? 18769,
        rotateToken,
      });
      onSettingsChanged(next);
      const cfg = await api.getMcpClientConfig();
      setMcpConfig(cfg);
      flash(rotateToken ? "Token rotated" : enabled ? "MCP server enabled" : "MCP server stopped");
    } catch (err) {
      onError(`mcp: ${err}`);
    }
  };

  const copyText = async (text: string, label: string) => {
    try {
      await navigator.clipboard.writeText(text);
      flash(`Copied ${label}`);
    } catch {
      onError("Clipboard write failed");
    }
  };

  const handleWipeAudio = async () => {
    if (!wipingArmed) {
      setWipingArmed(true);
      window.setTimeout(() => setWipingArmed(false), 3500);
      return;
    }
    setWipingArmed(false);
    try {
      const res = await api.wipeAllAudio();
      api.getArchiveStats().then(setArchiveStats).catch(() => {});
      flash(`Deleted audio (${formatBytes(res.freed_bytes)} freed)`);
    } catch (err) {
      onError(`wipe audio: ${err}`);
    }
  };

  const saveServer = async () => {
    setSavingServer(true);
    try {
      const s = await api.setServerConfig({
        sttProvider,
        llmProvider,
        serverUrl: serverUrl.trim(),
        serverToken: serverToken.trim() || undefined,
      });
      onSettingsChanged(s);
      setServerToken("");
      flash("Server saved");
      api.checkServerHealth().then(onServerHealthChanged).catch(() => {});
    } catch (err) {
      onError(`save server: ${err}`);
    } finally {
      setSavingServer(false);
    }
  };

  const testServer = async () => {
    setTesting(true);
    try {
      const h = await api.checkServerHealth(
        serverUrl.trim() || undefined,
        serverToken.trim() || undefined,
      );
      onServerHealthChanged(h);
      flash(`Connected (${h.latency_ms} ms)`);
    } catch (err) {
      onError(`connection failed: ${err}`);
    } finally {
      setTesting(false);
    }
  };

  const saveCloud = async () => {
    try {
      let s = await api.setApiKeys(dgKey.trim() || undefined, anKey.trim() || undefined);
      s = await api.setServerConfig({ sttProvider, llmProvider });
      if (llmProvider === "openai") {
        s = await api.setOpenAIConfig({
          apiKey: openaiKey || undefined,
          baseUrl: openaiBase,
          model: openaiModel,
        });
      }
      onSettingsChanged(s);
      setDgKey("");
      setAnKey("");
      setOpenaiKey("");
      flash("Fallback saved");
    } catch (err) {
      onError(`cloud settings: ${err}`);
    }
  };

  const keywords = settings?.keywords ?? [];
  const addKeyword = async () => {
    const clean = newTerm.trim();
    if (!clean) return;
    if (keywords.some((k) => k.toLowerCase() === clean.toLowerCase())) {
      setNewTerm("");
      return;
    }
    try {
      const next = await api.setVocab([...keywords, clean]);
      onSettingsChanged(next);
      setNewTerm("");
    } catch (err) {
      onError(`vocabulary: ${err}`);
    }
  };

  const removeKeyword = async (term: string) => {
    try {
      onSettingsChanged(await api.setVocab(keywords.filter((k) => k !== term)));
    } catch (err) {
      onError(`vocabulary: ${err}`);
    }
  };

  const toggleAllowedLang = async (code: string) => {
    const next = allowedLanguages.includes(code)
      ? allowedLanguages.filter((c) => c !== code)
      : [...allowedLanguages, code];
    setAllowedLanguages(next);
    try {
      const updated = await api.setCopilotSettings({
        autoTitle: settings?.auto_title ?? true,
        autoSummarize: settings?.auto_summarize ?? true,
        allowedLanguages: next,
        silenceAlertMins: settings?.silence_alert_mins ?? 10,
        callDetectEnabled: settings?.call_detect_enabled ?? true,
      });
      onSettingsChanged(updated);
    } catch (err) {
      onError(`languages: ${err}`);
    }
  };

  const computeMode = settings?.compute_mode ?? "auto";
  const retention = settings?.archive_retention ?? "7d";

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal-v2"
        role="dialog"
        aria-modal="true"
        aria-label="Settings"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-head">
          <h2>Settings</h2>
          <button type="button" className="icon-ghost" onClick={onClose} aria-label="Close">
            <CloseIcon size={15} />
          </button>
        </div>

        <div className="modal-tab-row" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={tab === "general"}
            className={`m-tab${tab === "general" ? " active" : ""}`}
            onClick={() => setTab("general")}
          >
            General
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "languages"}
            className={`m-tab${tab === "languages" ? " active" : ""}`}
            onClick={() => setTab("languages")}
          >
            Languages
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "privacy"}
            className={`m-tab${tab === "privacy" ? " active" : ""}`}
            onClick={() => setTab("privacy")}
          >
            Privacy &amp; Integrations
          </button>
        </div>

        <div className="modal-body scroll">
          {notice && <div className="settings-notice">{notice}</div>}

          {tab === "general" && (
            <>
              <div className="settings-group">
                <div className="settings-group-title">Compute Mode</div>
                <div className="compute-cards">
                  {COMPUTE_MODES.map((cm) => {
                    const active = computeMode === cm.id;
                    return (
                      <button
                        key={cm.id}
                        type="button"
                        className={`compute-card${active ? " active" : ""}`}
                        onClick={() => updateV2({ computeMode: cm.id }, `Compute: ${cm.label}`)}
                      >
                        <div className="compute-card-top">
                          <span>{cm.label}</span>
                          {active && <CheckIcon size={13} className="accent-icon" />}
                        </div>
                        <span className="compute-card-desc">{cm.desc}</span>
                      </button>
                    );
                  })}
                </div>
                <div className="settings-row">
                  <div>
                    <div className="sr-label">Apple Silicon Synthesis on Power</div>
                    <div className="sr-sub">
                      Uses your Mac when plugged in for deeper post-call recaps.
                    </div>
                  </div>
                  <label className="switch">
                    <input
                      type="checkbox"
                      checked={settings?.m5_ac_synthesis_enabled ?? true}
                      onChange={(e) =>
                        updateV2({ m5AcSynthesisEnabled: e.target.checked })
                      }
                    />
                    <span className="slider" />
                  </label>
                </div>
              </div>

              {sttProvider === "server" && (
                <div className="settings-group">
                  <div className="settings-group-title">
                    Transcription Speed {meetingRunning ? "· switches live" : ""}
                  </div>
                  <div className="speed-list">
                    {modelList.map((m) => {
                      const active = m.id === activePresetId;
                      const tier = tierMeta(m.tier);
                      return (
                        <button
                          key={m.id}
                          type="button"
                          className={`speed-row${active ? " active" : ""}`}
                          disabled={switchingModelId !== null}
                          onClick={() => selectModel(m)}
                        >
                          <div className="speed-main">
                            <span className="speed-name">
                              {tier.label} · {m.label}
                            </span>
                            <span className="speed-desc">{m.description}</span>
                          </div>
                          <span className="speed-meta">
                            {switchingModelId === m.id ? "Switching…" : active ? "Active" : m.latency_est}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="settings-group">
                <div className="settings-group-title">Audio &amp; Capture</div>
                <div className="settings-row">
                  <div>
                    <div className="sr-label">Capture Mode</div>
                    <div className="sr-sub">Online calls separate you from remote speakers.</div>
                  </div>
                  <select
                    className="sr-select"
                    value={settings?.audio_mode || "call"}
                    onChange={async (e) => {
                      try {
                        onSettingsChanged(
                          await api.setServerConfig({ audioMode: e.target.value }),
                        );
                      } catch (err) {
                        onError(`audio mode: ${err}`);
                      }
                    }}
                  >
                    <option value="call">Online Call</option>
                    <option value="room">In-Person Room</option>
                  </select>
                </div>

                <div className="settings-row">
                  <div>
                    <div className="sr-label">Local Audio Archive</div>
                    <div className="sr-sub">
                      Dual-track .m4a stored locally (0600, excluded from Time Machine) for snippet replay and voice refinement.
                      {archiveStats && archiveStats.file_count > 0
                        ? ` Using ${formatBytes(archiveStats.total_bytes)}.`
                        : ""}
                    </div>
                  </div>
                  <div className="sr-controls">
                    <select
                      className="sr-select"
                      value={retention}
                      onChange={(e) =>
                        updateV2(
                          { archiveRetention: e.target.value as ArchiveRetention },
                          "Audio retention updated",
                        )
                      }
                    >
                      {RETENTION_OPTIONS.map((o) => (
                        <option key={o.id} value={o.id}>
                          {o.label}
                        </option>
                      ))}
                    </select>
                    {archiveStats && archiveStats.file_count > 0 && (
                      <button
                        type="button"
                        className={`btn-ghost-xs${wipingArmed ? " danger-armed" : ""}`}
                        onClick={handleWipeAudio}
                        title="Delete all saved audio recordings"
                      >
                        <TrashIcon size={12} />
                        <span>{wipingArmed ? "Confirm wipe" : "Wipe"}</span>
                      </button>
                    )}
                  </div>
                </div>

                <div className="settings-row">
                  <div>
                    <div className="sr-label">Shared Slide Recognition</div>
                    <div className="sr-sub">
                      On-device OCR for allowlisted meeting windows only — improves jargon &amp; search.
                    </div>
                  </div>
                  <label className="switch">
                    <input
                      type="checkbox"
                      checked={settings?.visual_ocr_enabled ?? true}
                      onChange={(e) => updateV2({ visualOcrEnabled: e.target.checked })}
                    />
                    <span className="slider" />
                  </label>
                </div>

                <div className="settings-row">
                  <div>
                    <div className="sr-label">Default to Audio-Only</div>
                    <div className="sr-sub">Start meetings with slide capture paused.</div>
                  </div>
                  <label className="switch">
                    <input
                      type="checkbox"
                      checked={settings?.audio_only_default ?? false}
                      onChange={(e) => updateV2({ audioOnlyDefault: e.target.checked })}
                    />
                    <span className="slider" />
                  </label>
                </div>

                <div className="settings-row">
                  <div>
                    <div className="sr-label">Auto-Stop on Silence</div>
                    <div className="sr-sub">Prevents runaway recordings after a call ends.</div>
                  </div>
                  <div className="seg-pills">
                    {SILENCE_AUTO_STOP.map((opt) => (
                      <button
                        key={opt.mins}
                        type="button"
                        className={(settings?.silence_auto_stop_mins ?? 15) === opt.mins ? "active" : ""}
                        onClick={() => updateV2({ silenceAutoStopMins: opt.mins })}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              <div className="settings-group">
                <div className="settings-group-title">Voice Dictation (Flow)</div>
                <div className="settings-row">
                  <div>
                    <div className="sr-label">Enable Dutchie Flow</div>
                    <div className="sr-sub">
                      Dictate into any app — even during meetings (auto-mutes your meeting mic while speaking).
                    </div>
                  </div>
                  <label className="switch">
                    <input
                      type="checkbox"
                      checked={settings?.dictation_enabled ?? true}
                      onChange={(e) => updateDictation({ enabled: e.target.checked })}
                    />
                    <span className="slider" />
                  </label>
                </div>

                <div className="settings-row">
                  <div>
                    <div className="sr-label">Dictation Mode</div>
                    <div className="sr-sub">
                      Clean removes fillers and fixes self-corrections; Translate outputs {settings?.target_language || "English"}.
                    </div>
                  </div>
                  <div className="seg-pills">
                    {(
                      [
                        { id: "clean", label: "Clean" },
                        { id: "raw", label: "Raw" },
                        { id: "translate", label: "Translate" },
                      ] as { id: DictationMode; label: string }[]
                    ).map((m) => (
                      <button
                        key={m.id}
                        type="button"
                        className={(settings?.dictation_mode ?? "clean") === m.id ? "active" : ""}
                        onClick={() => updateDictation({ mode: m.id })}
                      >
                        {m.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="settings-row">
                  <div>
                    <div className="sr-label">Trigger</div>
                    <div className="sr-sub">
                      Hold Right ⌥ for push-to-talk or press ⌘⇧D hands-free.
                    </div>
                  </div>
                  <div className="seg-pills">
                    {(
                      [
                        { id: "right_option", label: "Right ⌥" },
                        { id: "hotkey", label: "⌘⇧D" },
                        { id: "both", label: "Both" },
                      ] as { id: DictationTrigger; label: string }[]
                    ).map((t) => (
                      <button
                        key={t.id}
                        type="button"
                        className={(settings?.dictation_trigger ?? "both") === t.id ? "active" : ""}
                        onClick={() => updateDictation({ trigger: t.id })}
                      >
                        {t.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="settings-row">
                  <div>
                    <div className="sr-label">Auto-paste into active cursor</div>
                    <div className="sr-sub">
                      Restores your clipboard automatically. Falls back to copy-only without Accessibility access.
                    </div>
                  </div>
                  <label className="switch">
                    <input
                      type="checkbox"
                      checked={settings?.dictation_auto_paste ?? true}
                      onChange={(e) => updateDictation({ autoPaste: e.target.checked })}
                    />
                    <span className="slider" />
                  </label>
                </div>

                <div className="settings-row">
                  <div>
                    <div className="sr-label">Accessibility Permission</div>
                    <div className="sr-sub">
                      Only needed to press ⌘V automatically into other apps.
                    </div>
                  </div>
                  <div className="sr-controls">
                    <span className={`ax-status-pill${axTrusted ? " ok" : " warn"}`}>
                      {axTrusted ? "Granted" : "Not granted"}
                    </span>
                    {!axTrusted && (
                      <>
                        <button
                          type="button"
                          className="btn-ghost-xs"
                          onClick={async () => {
                            try {
                              const r = await api.requestAccessibilityAccess();
                              setAxTrusted(r.trusted);
                              if (!r.trusted) flash("Approve in System Settings → Accessibility");
                            } catch (err) {
                              onError(`accessibility: ${err}`);
                            }
                          }}
                        >
                          Enable
                        </button>
                        <button
                          type="button"
                          className="btn-ghost-xs"
                          onClick={() => {
                            api.openAccessibilitySettings().catch(() => {});
                          }}
                        >
                          Open Settings
                        </button>
                      </>
                    )}
                  </div>
                </div>

                <div className="settings-row">
                  <div>
                    <div className="sr-label">Instant CPU when idle</div>
                    <div className="sr-sub">
                      Uses CPU Parakeet when no meeting is running so your GPU stays asleep (0 MiB VRAM).
                    </div>
                  </div>
                  <label className="switch">
                    <input
                      type="checkbox"
                      checked={settings?.dictation_instant_cpu ?? true}
                      onChange={(e) => updateDictation({ instantCpu: e.target.checked })}
                    />
                    <span className="slider" />
                  </label>
                </div>

                <div className="settings-row">
                  <div>
                    <div className="sr-label">Sound cues</div>
                    <div className="sr-sub">
                      Subtle knock sound on start &amp; release.
                    </div>
                  </div>
                  <label className="switch">
                    <input
                      type="checkbox"
                      checked={settings?.dictation_sound_enabled ?? true}
                      onChange={(e) => updateDictation({ soundEnabled: e.target.checked })}
                    />
                    <span className="slider" />
                  </label>
                </div>
              </div>

              <div className="settings-group">
                <div className="settings-group-title">Captions &amp; Calendar</div>
                <div className="settings-row">
                  <div>
                    <div className="sr-label">Hide Captions from Screen Share</div>
                    <div className="sr-sub">Keeps your overlay and rescue sheet private on Zoom/Teams.</div>
                  </div>
                  <label className="switch">
                    <input
                      type="checkbox"
                      checked={settings?.overlay_sharing_hidden ?? true}
                      onChange={async (e) => {
                        try {
                          onSettingsChanged(
                            await api.setOverlaySharingHidden(e.target.checked),
                          );
                        } catch (err) {
                          onError(`overlay privacy: ${err}`);
                        }
                      }}
                    />
                    <span className="slider" />
                  </label>
                </div>

                <div className="settings-row">
                  <div>
                    <div className="sr-label">Overlay Position</div>
                    <div className="sr-sub">Recenter subtitles on your primary display.</div>
                  </div>
                  <button
                    type="button"
                    className="btn-ghost-sm"
                    onClick={async () => {
                      await api.resetOverlayPosition();
                      flash("Overlay reset");
                    }}
                  >
                    <ResetPosIcon size={12} />
                    <span>Reset</span>
                  </button>
                </div>

                <div className="settings-row">
                  <div>
                    <div className="sr-label">Auto-Title &amp; Recap on End</div>
                    <div className="sr-sub">Automatically name calls and generate a recap when you stop.</div>
                  </div>
                  <label className="switch">
                    <input
                      type="checkbox"
                      checked={settings?.auto_summarize ?? true}
                      onChange={async (e) => {
                        try {
                          onSettingsChanged(
                            await api.setCopilotSettings({
                              autoTitle: e.target.checked,
                              autoSummarize: e.target.checked,
                              allowedLanguages,
                              silenceAlertMins: settings?.silence_alert_mins ?? 10,
                              callDetectEnabled: settings?.call_detect_enabled ?? true,
                            }),
                          );
                        } catch (err) {
                          onError(`copilot: ${err}`);
                        }
                      }}
                    />
                    <span className="slider" />
                  </label>
                </div>

                <div className="settings-row">
                  <div>
                    <div className="sr-label">Active Call Detection</div>
                    <div className="sr-sub">Suggest starting when Zoom, Teams, or Meet activates your mic.</div>
                  </div>
                  <label className="switch">
                    <input
                      type="checkbox"
                      checked={settings?.call_detect_enabled ?? true}
                      onChange={async (e) => {
                        try {
                          onSettingsChanged(
                            await api.setCopilotSettings({
                              autoTitle: settings?.auto_title ?? true,
                              autoSummarize: settings?.auto_summarize ?? true,
                              allowedLanguages,
                              silenceAlertMins: settings?.silence_alert_mins ?? 10,
                              callDetectEnabled: e.target.checked,
                            }),
                          );
                        } catch (err) {
                          onError(`copilot: ${err}`);
                        }
                      }}
                    />
                    <span className="slider" />
                  </label>
                </div>

                <div className="settings-row">
                  <div>
                    <div className="sr-label">Calendar Context (On-Device)</div>
                    <div className="sr-sub">Auto-titles meetings &amp; improves speaker matching for upcoming calls.</div>
                  </div>
                  <button
                    type="button"
                    className="btn-ghost-sm"
                    onClick={async () => {
                      try {
                        const res = await api.connectCalendar();
                        if (res.enabled) {
                          onSettingsChanged(await api.getSettings());
                          flash("Calendar connected");
                        } else {
                          flash("Calendar access not granted");
                        }
                      } catch (err) {
                        onError(`calendar: ${err}`);
                      }
                    }}
                  >
                    <CalendarIcon size={12} />
                    <span>{settings?.calendar_enabled ? "Connected" : "Connect"}</span>
                  </button>
                </div>
              </div>
            </>
          )}

          {tab === "languages" && (
            <>
              <div className="settings-group">
                <div className="settings-row">
                  <div>
                    <div className="sr-label">Spoken Language</div>
                    <div className="sr-sub">Use Auto-detect for mixed Dutch + English calls.</div>
                  </div>
                  <select
                    className="sr-select"
                    value={sourceLang}
                    onChange={async (e) => {
                      setSourceLang(e.target.value);
                      try {
                        onSettingsChanged(await api.setSourceLanguage(e.target.value));
                      } catch (err) {
                        onError(`source language: ${err}`);
                      }
                    }}
                  >
                    {SOURCE_LANG_OPTIONS.map((o) => (
                      <option key={o.code} value={o.code}>
                        {o.label}
                      </option>
                    ))}
                  </select>
                </div>

                {sourceLang === "multi" && (
                  <div className="settings-row stacked">
                    <div className="sr-label">Expected Languages</div>
                    <div className="lang-chips">
                      {ALLOWED_LANG_CHIPS.map((c) => {
                        const active = allowedLanguages.includes(c.code);
                        return (
                          <button
                            key={c.code}
                            type="button"
                            className={`sb-chip${active ? " active" : ""}`}
                            onClick={() => toggleAllowedLang(c.code)}
                          >
                            {c.label}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                <div className="settings-row">
                  <div>
                    <div className="sr-label">Translate Into</div>
                    <div className="sr-sub">Used for captions, summaries, and live rescue.</div>
                  </div>
                  <select
                    className="sr-select"
                    value={LANG_OPTIONS.includes(targetLang) ? targetLang : "English"}
                    onChange={async (e) => {
                      setTargetLang(e.target.value);
                      try {
                        onSettingsChanged(await api.setTargetLanguage(e.target.value));
                      } catch (err) {
                        onError(`target language: ${err}`);
                      }
                    }}
                  >
                    {LANG_OPTIONS.map((l) => (
                      <option key={l} value={l}>
                        {l}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="settings-group">
                <div className="settings-group-title">Learned Vocabulary</div>
                <p className="sr-sub" style={{ marginTop: 0 }}>
                  Terms are learned automatically from your slides, calendar, and inline transcript edits.
                </p>
                <div className="vocab-add-row">
                  <input
                    type="text"
                    placeholder="Add a name, acronym, or term…"
                    value={newTerm}
                    onChange={(e) => setNewTerm(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") addKeyword();
                    }}
                  />
                  <button type="button" className="btn-accent-xs" onClick={addKeyword}>
                    Add
                  </button>
                </div>
                {keywords.length > 0 && (
                  <div className="vocab-tag-cloud">
                    {keywords.map((k) => (
                      <span key={k} className="vocab-tag">
                        <span>{k}</span>
                        <button
                          type="button"
                          onClick={() => removeKeyword(k)}
                          aria-label={`Remove ${k}`}
                        >
                          <CloseIcon size={10} />
                        </button>
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </>
          )}

          {tab === "privacy" && (
            <>
              <AgentSettingsSection
                settings={settings}
                onSettingsChanged={onSettingsChanged}
                onFlash={flash}
                onError={onError}
              />

              <div className="settings-group">
                <div className="privacy-banner">
                  <ShieldIcon size={16} className="emerald-icon" />
                  <div>
                    <div className="sr-label">Private Self-Hosted Processing</div>
                    <div className="sr-sub">
                      Tokens are stored locally (0600). Transcripts stay on your Mac and your private server unless you enable an external model or MCP connector.
                    </div>
                  </div>
                </div>

                <label className="field-label">
                  <span>Private Server URL</span>
                  <input
                    type="text"
                    value={serverUrl}
                    onChange={(e) => setServerUrl(e.target.value)}
                    placeholder="https://your-server.your-tailnet.ts.net:8448"
                    autoComplete="off"
                  />
                </label>

                <label className="field-label">
                  <span>
                    Bearer Token
                    {settings?.server_token_set && (
                      <em className="muted-inline"> (stored locally, 0600)</em>
                    )}
                  </span>
                  <input
                    type="password"
                    value={serverToken}
                    onChange={(e) => setServerToken(e.target.value)}
                    placeholder="Leave blank to keep existing token"
                    autoComplete="off"
                  />
                </label>

                <div className="btn-row-tight">
                  <button
                    type="button"
                    className="btn-accent-sm"
                    disabled={savingServer}
                    onClick={saveServer}
                  >
                    {savingServer ? "Saving…" : "Save"}
                  </button>
                  <button
                    type="button"
                    className="btn-ghost-sm"
                    disabled={testing}
                    onClick={testServer}
                  >
                    {testing ? "Testing…" : "Test connection"}
                  </button>
                </div>
              </div>

              <div className="settings-group">
                <div className="settings-row">
                  <div>
                    <div className="sr-label">Local Read-Only MCP Server</div>
                    <div className="sr-sub">
                      Let Claude Code, Cursor, or Raycast search meetings locally (127.0.0.1, Bearer auth). External cloud clients may send retrieved snippets to their API.
                    </div>
                  </div>
                  <label className="switch">
                    <input
                      type="checkbox"
                      checked={Boolean(settings?.mcp_enabled)}
                      onChange={(e) => toggleMcp(e.target.checked)}
                    />
                    <span className="slider" />
                  </label>
                </div>

                {settings?.mcp_enabled && mcpConfig && (
                  <div className="mcp-box">
                    <div className="mcp-status">
                      <span className={`sb-status-dot ${mcpConfig.running ? "ok" : "idle"}`} />
                      <span>
                        {mcpConfig.running ? `Listening on ${mcpConfig.url}` : "Stopped"}
                      </span>
                    </div>
                    <div className="btn-row-tight">
                      <button
                        type="button"
                        className="btn-ghost-xs"
                        onClick={() => copyText(mcpConfig.claude_json, "Claude config")}
                      >
                        <CopyIcon size={11} />
                        <span>Copy Claude Config</span>
                      </button>
                      <button
                        type="button"
                        className="btn-ghost-xs"
                        onClick={() => copyText(mcpConfig.cursor_json, "Cursor config")}
                      >
                        <CopyIcon size={11} />
                        <span>Copy Cursor Config</span>
                      </button>
                      <button
                        type="button"
                        className="btn-ghost-xs"
                        onClick={() => toggleMcp(true, true)}
                      >
                        Rotate token
                      </button>
                    </div>
                  </div>
                )}
              </div>

              <div className="settings-group">
                <button
                  type="button"
                  className="disclosure-head"
                  onClick={() => setCloudOpen((v) => !v)}
                >
                  {cloudOpen ? <ChevronDownIcon size={13} /> : <ChevronRightIcon size={13} />}
                  <span>Cloud &amp; External Fallback</span>
                </button>
                {cloudOpen && (
                  <div className="disclosure-body">
                    <div className="settings-row">
                      <span className="sr-label">Speech-to-Text</span>
                      <select
                        className="sr-select"
                        value={sttProvider}
                        onChange={(e) => setSttProvider(e.target.value)}
                      >
                        <option value="server">Private Server</option>
                        <option value="deepgram">Deepgram Cloud</option>
                      </select>
                    </div>
                    <div className="settings-row">
                      <span className="sr-label">LLM Provider</span>
                      <select
                        className="sr-select"
                        value={llmProvider}
                        onChange={(e) => setLlmProvider(e.target.value)}
                      >
                        <option value="server">Private Server</option>
                        <option value="anthropic">Anthropic</option>
                        <option value="openai">OpenAI-compatible</option>
                      </select>
                    </div>
                    {sttProvider === "deepgram" && (
                      <label className="field-label">
                        <span>Deepgram API Key</span>
                        <input
                          type="password"
                          value={dgKey}
                          onChange={(e) => setDgKey(e.target.value)}
                          placeholder={settings?.deepgram_set ? "Stored locally (0600)" : "dg_..."}
                        />
                      </label>
                    )}
                    {llmProvider === "anthropic" && (
                      <label className="field-label">
                        <span>Anthropic API Key</span>
                        <input
                          type="password"
                          value={anKey}
                          onChange={(e) => setAnKey(e.target.value)}
                          placeholder={settings?.anthropic_set ? "Stored locally (0600)" : "sk-ant-..."}
                        />
                      </label>
                    )}
                    {llmProvider === "openai" && (
                      <>
                        <label className="field-label">
                          <span>Endpoint Base URL</span>
                          <input
                            type="text"
                            value={openaiBase}
                            onChange={(e) => setOpenaiBase(e.target.value)}
                            placeholder="http://localhost:11434/v1"
                          />
                        </label>
                        <label className="field-label">
                          <span>Model</span>
                          <input
                            type="text"
                            value={openaiModel}
                            onChange={(e) => setOpenaiModel(e.target.value)}
                            placeholder="qwen3:4b"
                          />
                        </label>
                        <label className="field-label">
                          <span>API Key (optional)</span>
                          <input
                            type="password"
                            value={openaiKey}
                            onChange={(e) => setOpenaiKey(e.target.value)}
                            placeholder={settings?.openai_set ? "Stored locally (0600 — leave blank to keep)" : "Optional for local Ollama/vLLM"}
                          />
                        </label>
                      </>
                    )}
                    <button type="button" className="btn-accent-xs" onClick={saveCloud}>
                      Save Fallback
                    </button>
                  </div>
                )}
              </div>

              <div className="settings-group">
                <button
                  type="button"
                  className="disclosure-head"
                  onClick={() => setDiagnosticsOpen((v) => !v)}
                >
                  {diagnosticsOpen ? <ChevronDownIcon size={13} /> : <ChevronRightIcon size={13} />}
                  <span>Developer Diagnostics</span>
                </button>
                {diagnosticsOpen && (
                  <div className="disclosure-body diag-grid">
                    <div>
                      <span className="diag-k">Active Route</span>
                      <span className="diag-v">{computeStatus?.active_route || "—"}</span>
                    </div>
                    <div>
                      <span className="diag-k">Power / Thermal</span>
                      <span className="diag-v">
                        {computeStatus
                          ? `${computeStatus.ac_power ? "AC" : "Battery"} · ${computeStatus.thermal_state}`
                          : "—"}
                      </span>
                    </div>
                    <div>
                      <span className="diag-k">Free RAM</span>
                      <span className="diag-v">
                        {computeStatus ? `${computeStatus.available_ram_mb} MB` : "—"}
                      </span>
                    </div>
                    <div>
                      <span className="diag-k">Server GPU</span>
                      <span className="diag-v">
                        {serverHealth?.gpu
                          ? `${serverHealth.gpu.vram_used_mib}/${serverHealth.gpu.vram_total_mib} MiB · ${serverHealth.latency_ms}ms`
                          : serverHealth?.ok
                            ? `Sleeping · ${serverHealth.latency_ms}ms`
                            : "Offline"}
                      </span>
                    </div>
                    <div>
                      <span className="diag-k">STT / LLM</span>
                      <span className="diag-v">
                        {serverHealth ? `${serverHealth.stt_model} · ${serverHealth.llm_model}` : "—"}
                      </span>
                    </div>
                    <div>
                      <span className="diag-k">Local llama-server</span>
                      <span className="diag-v">
                        {computeStatus?.local_llm_detected ? computeStatus.local_llm_bin : "Not detected"}
                      </span>
                    </div>

                    <label className="field-label diag-span">
                      <span>Custom local llama-server binary (optional)</span>
                      <input
                        type="text"
                        value={localLlmPath}
                        onChange={(e) => setLocalLlmPath(e.target.value)}
                        placeholder="/opt/homebrew/bin/llama-server"
                      />
                    </label>
                    <label className="field-label diag-span">
                      <span>Custom local GGUF model path (optional)</span>
                      <input
                        type="text"
                        value={localLlmModelPath}
                        onChange={(e) => setLocalLlmModelPath(e.target.value)}
                        placeholder="/path/to/model.gguf"
                      />
                    </label>
                    <div className="btn-row-tight diag-span">
                      <button
                        type="button"
                        className="btn-ghost-xs"
                        onClick={() =>
                          updateV2(
                            { localLlmPath, localLlmModelPath },
                            "Local paths saved",
                          )
                        }
                      >
                        Save local paths
                      </button>
                      {serverHealth?.gpu_state === "active" &&
                        serverHealth.active_sessions === 0 && (
                          <button
                            type="button"
                            className="btn-ghost-xs"
                            disabled={unloading}
                            onClick={async () => {
                              setUnloading(true);
                              try {
                                onServerHealthChanged(await api.unloadServerGpu());
                                flash("GPU unloaded");
                              } catch (err) {
                                onError(`unload GPU: ${err}`);
                              } finally {
                                setUnloading(false);
                              }
                            }}
                          >
                            {unloading ? "Unloading…" : "Free GPU Now"}
                          </button>
                        )}
                    </div>
                  </div>
                )}
              </div>
            </>
          )}
        </div>

        <div className="modal-foot">
          <button type="button" className="btn-ghost-sm" onClick={onClose}>
            Done
          </button>
        </div>
      </div>
    </div>
  );
}
