import { useEffect, useMemo, useState } from "react";
import { api } from "../lib/tauri";
import { LANG_OPTIONS, SOURCE_LANG_OPTIONS } from "../lib/lang";
import {
  DEFAULT_STT_MODELS,
  DEFAULT_STT_PRESET_ID,
  formatVram,
  shortModelLabel,
  tierMeta,
} from "../lib/models";
import type {
  ServerHealth,
  SettingsView,
  SttModelInfo,
  SttModelsResponse,
} from "../lib/types";

interface Props {
  settings: SettingsView | null;
  serverHealth: ServerHealth | null;
  meetingRunning?: boolean;
  onSettingsChanged: (s: SettingsView) => void;
  onServerHealthChanged: (h: ServerHealth | null) => void;
  onClose: () => void;
  onError: (msg: string) => void;
}

type Tab = "privacy" | "languages" | "cloud";

export function SettingsModal({
  settings,
  serverHealth,
  meetingRunning = false,
  onSettingsChanged,
  onServerHealthChanged,
  onClose,
  onError,
}: Props) {
  const [tab, setTab] = useState<Tab>("privacy");

  // Private GPU Server state
  const [sttProvider, setSttProvider] = useState(settings?.stt_provider || "server");
  const [llmProvider, setLlmProvider] = useState(settings?.llm_provider || "server");
  const [serverUrl, setServerUrl] = useState(settings?.server_url || "");
  const [serverToken, setServerToken] = useState("");
  const [audioMode, setAudioMode] = useState(settings?.audio_mode || "call");
  const [savingServer, setSavingServer] = useState(false);
  const [testing, setTesting] = useState(false);
  const [unloadingGpu, setUnloadingGpu] = useState(false);
  const [testErr, setTestErr] = useState<string | null>(null);

  // STT Model selector state
  const [modelsResp, setModelsResp] = useState<SttModelsResponse | null>(null);
  const [switchingModelId, setSwitchingModelId] = useState<string | null>(null);

  // Language & vocab state
  const [sourceLang, setSourceLang] = useState(settings?.source_language || "multi");
  const [targetLang, setTargetLang] = useState(settings?.target_language || "English");
  const [customTargetMode, setCustomTargetMode] = useState(
    () => !LANG_OPTIONS.includes(settings?.target_language || "English"),
  );
  const [vocabText, setVocabText] = useState((settings?.keywords ?? []).join("\n"));
  const [savingVocab, setSavingVocab] = useState(false);

  // Cloud / external fallback state
  const [dg, setDg] = useState("");
  const [an, setAn] = useState("");
  const [openaiKey, setOpenaiKey] = useState("");
  const [openaiBase, setOpenaiBase] = useState(settings?.openai_base_url || "");
  const [openaiModel, setOpenaiModel] = useState(settings?.openai_model || "");
  const [savingCloud, setSavingCloud] = useState(false);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);

  const flash = (msg: string) => {
    setSavedNotice(msg);
    window.setTimeout(() => setSavedNotice((m) => (m === msg ? null : m)), 3200);
  };

  // Close modal on Escape.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  // Keep synced if settings change externally (e.g. TopBar toggles while modal open).
  useEffect(() => {
    if (!settings) return;
    setAudioMode(settings.audio_mode || "call");
    setSourceLang(settings.source_language || "multi");
    setTargetLang(settings.target_language || "English");
    if (LANG_OPTIONS.includes(settings.target_language || "English")) {
      setCustomTargetMode(false);
    }
  }, [settings?.audio_mode, settings?.source_language, settings?.target_language]);

  // Always refresh live server health + available STT models when opening Settings.
  useEffect(() => {
    let cancelled = false;
    if (!settings?.server_url) return;
    api
      .checkServerHealth()
      .then((h) => {
        if (!cancelled) onServerHealthChanged(h);
      })
      .catch(() => {});
    api
      .listServerSttModels()
      .then((resp) => {
        if (!cancelled) setModelsResp(resp);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [settings?.server_url]);

  const modelList = useMemo<SttModelInfo[]>(() => {
    if (modelsResp?.models && modelsResp.models.length > 0) {
      return modelsResp.models;
    }
    if (
      serverHealth?.available_stt_models &&
      serverHealth.available_stt_models.length > 0
    ) {
      return serverHealth.available_stt_models;
    }
    return DEFAULT_STT_MODELS;
  }, [modelsResp, serverHealth?.available_stt_models]);

  const activePresetId =
    settings?.stt_model ||
    modelsResp?.active_preset ||
    serverHealth?.stt_preset ||
    DEFAULT_STT_PRESET_ID;

  const activeModelObj = useMemo(
    () => modelList.find((m) => m.id === activePresetId) ?? modelList[0],
    [modelList, activePresetId],
  );

  const activeModelTitle =
    activeModelObj?.label ||
    shortModelLabel(serverHealth?.stt_model || activePresetId);

  const selectSttModel = async (model: SttModelInfo) => {
    if (switchingModelId) return;
    if (model.id === activePresetId && !serverHealth?.stt_loading) return;
    setSwitchingModelId(model.id);
    setTestErr(null);
    try {
      const res = await api.setSttModel(model.id);
      if (res.settings) {
        onSettingsChanged(res.settings);
      } else {
        const fresh = await api.getSettings();
        onSettingsChanged(fresh);
      }
      const [h, m] = await Promise.allSettled([
        api.checkServerHealth(),
        api.listServerSttModels(),
      ]);
      if (h.status === "fulfilled") onServerHealthChanged(h.value);
      if (m.status === "fulfilled") setModelsResp(m.value);

      if (res.reloaded) {
        flash(`✓ Switched live transcription to ${model.label}`);
      } else {
        flash(
          `✓ Selected ${model.label} (GPU stays idle at 0 MiB until you Start)`,
        );
      }
    } catch (err) {
      onError(`switch STT model: ${err}`);
    } finally {
      setSwitchingModelId(null);
    }
  };

  const savePrivateServer = async () => {
    setSavingServer(true);
    setTestErr(null);
    try {
      const s = await api.setServerConfig({
        sttProvider,
        llmProvider,
        serverUrl,
        serverToken: serverToken || undefined,
        audioMode,
      });
      onSettingsChanged(s);
      setServerToken("");
      flash("✓ Server & privacy settings saved");
      if (s.server_url) {
        try {
          const [h, m] = await Promise.all([
            api.checkServerHealth(),
            api.listServerSttModels().catch(() => null),
          ]);
          onServerHealthChanged(h);
          if (m) setModelsResp(m);
        } catch (err) {
          setTestErr(String(err));
          onServerHealthChanged(null);
        }
      }
    } catch (err) {
      onError(`save server config: ${err}`);
    } finally {
      setSavingServer(false);
    }
  };

  const testConnection = async () => {
    setTesting(true);
    setTestErr(null);
    try {
      const h = await api.checkServerHealth(
        serverUrl.trim() || undefined,
        serverToken.trim() || undefined,
      );
      onServerHealthChanged(h);
      api
        .listServerSttModels()
        .then(setModelsResp)
        .catch(() => {});
      flash(`✓ Connected (${h.latency_ms} ms)`);
    } catch (err) {
      onServerHealthChanged(null);
      setTestErr(String(err));
    } finally {
      setTesting(false);
    }
  };

  const freeGpuNow = async () => {
    setUnloadingGpu(true);
    try {
      const h = await api.unloadServerGpu();
      onServerHealthChanged(h);
      api
        .listServerSttModels()
        .then(setModelsResp)
        .catch(() => {});
      flash("✓ GPU unloaded — 0 MiB VRAM in use");
    } catch (err) {
      onError(`unload GPU: ${err}`);
    } finally {
      setUnloadingGpu(false);
    }
  };

  const enableFullPrivateMode = async () => {
    setSttProvider("server");
    setLlmProvider("server");
    setSavingServer(true);
    try {
      const s = await api.setServerConfig({
        sttProvider: "server",
        llmProvider: "server",
        serverUrl: serverUrl || undefined,
        serverToken: serverToken || undefined,
        audioMode,
      });
      onSettingsChanged(s);
      setServerToken("");
      flash("✓ Full Private GPU Mode active (0 cloud requests)");
    } catch (err) {
      onError(`private mode: ${err}`);
    } finally {
      setSavingServer(false);
    }
  };

  const saveSourceLang = async (code: string) => {
    setSourceLang(code);
    try {
      onSettingsChanged(await api.setSourceLanguage(code));
    } catch (err) {
      onError(`source language: ${err}`);
    }
  };

  const saveTargetLang = async (lang: string) => {
    const clean = lang.trim();
    if (!clean) return;
    setTargetLang(clean);
    try {
      onSettingsChanged(await api.setTargetLanguage(clean));
    } catch (err) {
      onError(`target language: ${err}`);
    }
  };

  const saveVocab = async () => {
    setSavingVocab(true);
    try {
      const words = vocabText
        .split("\n")
        .map((s) => s.trim())
        .filter((s) => s.length > 0);
      onSettingsChanged(await api.setVocab(words));
      flash(`✓ Saved ${words.length} vocabulary terms`);
    } catch (err) {
      onError(`vocab: ${err}`);
    } finally {
      setSavingVocab(false);
    }
  };

  const resetOverlayPos = async () => {
    try {
      await api.resetOverlayPosition();
      flash("✓ Subtitle overlay reset to bottom-center");
    } catch (err) {
      onError(`reset overlay: ${err}`);
    }
  };

  const saveCloudKeys = async () => {
    setSavingCloud(true);
    try {
      let s = await api.setApiKeys(dg.trim() || undefined, an.trim() || undefined);
      s = await api.setServerConfig({ sttProvider, llmProvider });
      if (llmProvider === "openai") {
        s = await api.setOpenAIConfig({
          apiKey: openaiKey || undefined,
          baseUrl: openaiBase,
          model: openaiModel,
        });
      }
      onSettingsChanged(s);
      setDg("");
      setAn("");
      setOpenaiKey("");
      flash("✓ Provider settings saved");
    } catch (err) {
      onError(`save cloud settings: ${err}`);
    } finally {
      setSavingCloud(false);
    }
  };

  const vramTotalMib = serverHealth?.gpu?.vram_total_mib ?? 0;
  const vramPct =
    serverHealth?.gpu && vramTotalMib > 0
      ? Math.round((serverHealth.gpu.vram_used_mib / vramTotalMib) * 100)
      : 0;

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal modal-wide" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <h2>Settings</h2>
            <p className="muted modal-subtitle">
              All keys &amp; transcripts stay locally in{" "}
              <code>~/Library/Application Support</code>.
            </p>
          </div>
          <button className="ghost" onClick={onClose} title="Close (Esc)">
            ✕
          </button>
        </div>

        <div className="modal-tabs">
          <button
            className={`tab-btn${tab === "privacy" ? " active" : ""}`}
            onClick={() => setTab("privacy")}
          >
            🔒 Private GPU Server
          </button>
          <button
            className={`tab-btn${tab === "languages" ? " active" : ""}`}
            onClick={() => setTab("languages")}
          >
            🌐 Languages &amp; Overlay
          </button>
          <button
            className={`tab-btn${tab === "cloud" ? " active" : ""}`}
            onClick={() => setTab("cloud")}
          >
            ☁ Cloud / External Fallback
          </button>
        </div>

        <div className="modal-scroll">
          {savedNotice && <div className="info-card ok-card">{savedNotice}</div>}

          {tab === "privacy" && (
            <>
              <div className="info-card privacy-card">
                <div className="card-title">
                  100% Private Self-Hosted GPU Processing
                </div>
                <p className="muted small" style={{ margin: "4px 0 8px" }}>
                  Audio, speaker voiceprints, transcription ({activeModelTitle}),
                  translation, summaries, and chat all run privately on your own
                  Tailscale GPU server — zero cloud APIs, zero per-minute cost.
                </p>
                {!(sttProvider === "server" && llmProvider === "server") && (
                  <button
                    className="primary"
                    onClick={enableFullPrivateMode}
                    disabled={savingServer}
                  >
                    Switch both STT + LLM to Private GPU Server
                  </button>
                )}
              </div>

              {sttProvider === "server" && (
                <div className="model-picker-section">
                  <div className="section-row" style={{ marginTop: 4 }}>
                    <span className="section-label">
                      Transcription Model (Speed vs Accuracy)
                    </span>
                    <span className="muted small">
                      {meetingRunning
                        ? "Hot-switches mid-meeting (~2–3s)"
                        : serverHealth?.gpu_state === "sleeping"
                          ? "Switching preserves 0 MiB idle VRAM"
                          : "Applies immediately"}
                    </span>
                  </div>
                  <div className="model-card-list" role="radiogroup" aria-label="STT Model">
                    {modelList.map((m) => {
                      const isSelected = m.id === activePresetId;
                      const isSwitching = switchingModelId === m.id;
                      const isLoaded =
                        isSelected &&
                        (modelsResp?.stt_loaded || serverHealth?.stt_loaded);
                      const tier = tierMeta(m.tier);

                      return (
                        <button
                          key={m.id}
                          type="button"
                          role="radio"
                          aria-checked={isSelected}
                          className={`model-card${isSelected ? " active" : ""}${
                            isSwitching ? " switching" : ""
                          }`}
                          disabled={switchingModelId !== null}
                          onClick={() => selectSttModel(m)}
                        >
                          <div className="model-card-top">
                            <div className="model-card-title-row">
                              <span
                                className={`model-radio${isSelected ? " checked" : ""}`}
                              />
                              <span className="model-card-name">{m.label}</span>
                              <span className={`model-tier-badge ${tier.cls}`}>
                                {tier.icon} {tier.label}
                              </span>
                              {m.recommended && (
                                <span className="model-rec-badge">Recommended</span>
                              )}
                            </div>
                            <span
                              className={`model-state-pill${
                                isSwitching
                                  ? " switching"
                                  : isLoaded
                                    ? " loaded"
                                    : isSelected
                                      ? " selected"
                                      : ""
                              }`}
                            >
                              {isSwitching
                                ? "Switching…"
                                : isLoaded
                                  ? "● Loaded"
                                  : isSelected
                                    ? "Selected"
                                    : m.cached
                                      ? "Cached"
                                      : "Downloads on use"}
                            </span>
                          </div>
                          <div className="model-card-meta">
                            <span className="model-meta-pill">
                              ⏱ {m.latency_est}
                            </span>
                            <span className="model-meta-pill">
                              💾 {formatVram(m.vram_mib_est)}
                            </span>
                            <span className="model-meta-pill">
                              🌐 {m.languages}
                            </span>
                            {m.supports_keywords ? (
                              <span className="model-meta-pill ok">
                                ✓ Vocab hotwords
                              </span>
                            ) : (
                              <span className="model-meta-pill muted">
                                No hotwords
                              </span>
                            )}
                          </div>
                          {m.description && (
                            <div className="model-card-desc">{m.description}</div>
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              <label>
                <span>Private Server URL (Tailscale HTTPS or LAN)</span>
                <input
                  type="text"
                  value={serverUrl}
                  onChange={(e) => setServerUrl(e.target.value)}
                  placeholder="https://your-server.your-tailnet.ts.net:8448"
                  autoComplete="off"
                />
                <small>
                  Exposed privately over Tailscale Serve HTTPS (WireGuard + TLS,
                  unreachable from the public internet).
                </small>
              </label>

              <label>
                <span>
                  Server Bearer Token
                  {settings?.server_token_set && (
                    <em className="muted">
                      {" "}
                      (currently set — leave blank to keep)
                    </em>
                  )}
                </span>
                <input
                  type="password"
                  value={serverToken}
                  onChange={(e) => setServerToken(e.target.value)}
                  placeholder="Paste token from /etc/onetruedutchie/api_token"
                  autoComplete="off"
                />
              </label>

              <label>
                <span>Audio Capture Mode</span>
                <select
                  value={audioMode}
                  onChange={(e) => setAudioMode(e.target.value)}
                >
                  <option value="call">
                    Online Call (Teams / Zoom / Meet) — Mic = You, System Audio =
                    Remote Speakers
                  </option>
                  <option value="room">
                    In-Person Room — Multi-speaker voice fingerprinting on
                    Microphone
                  </option>
                </select>
                <small>
                  You can also switch modes live mid-meeting from the top bar.
                </small>
              </label>

              <div className="btn-row" style={{ marginTop: 14 }}>
                <button
                  className="primary"
                  onClick={savePrivateServer}
                  disabled={savingServer}
                >
                  {savingServer ? "Saving…" : "Save Server Settings"}
                </button>
                <button
                  className="ghost-btn"
                  onClick={testConnection}
                  disabled={testing || (!serverUrl.trim() && !settings?.server_url)}
                >
                  {testing ? "Testing…" : "⚡ Test Connection"}
                </button>
              </div>

              {testErr && (
                <div className="info-card err-card" style={{ marginTop: 12 }}>
                  Connection failed: {testErr}
                </div>
              )}

              {serverHealth && (
                <div className="gpu-health-card">
                  <div className="gpu-health-top">
                    <span className="gpu-badge-ok">
                      ●{" "}
                      {serverHealth.gpu_state === "sleeping"
                        ? "Sleeping (0 MiB idle)"
                        : "GPU Active"}{" "}
                      · {serverHealth.latency_ms} ms
                    </span>
                    <div className="btn-row">
                      {serverHealth.gpu_state === "active" &&
                        serverHealth.active_sessions === 0 && (
                          <button
                            className="ghost"
                            onClick={freeGpuNow}
                            disabled={unloadingGpu}
                          >
                            {unloadingGpu ? "Unloading…" : "💤 Free GPU Now"}
                          </button>
                        )}
                      <span className="muted small">
                        {serverHealth.speakers_count} voiceprints
                      </span>
                    </div>
                  </div>
                  <div className="gpu-grid">
                    <div>
                      <div className="muted small">GPU</div>
                      <div className="gpu-val">
                        {serverHealth.gpu?.name || "CUDA GPU"}
                      </div>
                    </div>
                    <div>
                      <div className="muted small">VRAM Usage</div>
                      <div className="gpu-val">
                        {serverHealth.gpu?.vram_used_mib ?? 0} /{" "}
                        {vramTotalMib} MiB ({vramPct}%)
                      </div>
                    </div>
                    <div>
                      <div className="muted small">Speech-to-Text</div>
                      <div className="gpu-val">
                        {activeModelTitle}{" "}
                        {serverHealth.stt_loaded ? "●" : "(on demand)"}
                      </div>
                    </div>
                    <div>
                      <div className="muted small">Local LLM</div>
                      <div className="gpu-val">
                        {serverHealth.llm_model}{" "}
                        {serverHealth.llm_loaded ? "●" : "(on demand)"}
                      </div>
                    </div>
                    <div>
                      <div className="muted small">Speaker Fingerprinting</div>
                      <div className="gpu-val">
                        {serverHealth.speaker_model || "WeSpeaker ResNet293-LM"}
                      </div>
                    </div>
                    <div>
                      <div className="muted small">Auto-Unload Idle</div>
                      <div className="gpu-val">
                        {serverHealth.idle_unload_s
                          ? `${Math.round(serverHealth.idle_unload_s / 60)} min after stop`
                          : "Manual"}
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </>
          )}

          {tab === "languages" && (
            <>
              <label>
                <span>Source language (what’s being spoken)</span>
                <select
                  value={sourceLang}
                  onChange={(e) => saveSourceLang(e.target.value)}
                >
                  {SOURCE_LANG_OPTIONS.map((o) => (
                    <option key={o.code} value={o.code}>
                      {o.label}
                    </option>
                  ))}
                </select>
                <small>
                  Locking to a single language (e.g. Dutch) gives sharper accuracy
                  when you know the meeting language. Use Auto-detect for mixed
                  Dutch + English calls.
                </small>
              </label>

              <label>
                <span>Target language (translation, summary, chat)</span>
                <select
                  value={
                    !customTargetMode && LANG_OPTIONS.includes(targetLang)
                      ? targetLang
                      : "__custom"
                  }
                  onChange={(e) => {
                    if (e.target.value === "__custom") {
                      setCustomTargetMode(true);
                      if (LANG_OPTIONS.includes(targetLang)) {
                        setTargetLang("");
                      }
                    } else {
                      setCustomTargetMode(false);
                      saveTargetLang(e.target.value);
                    }
                  }}
                >
                  {LANG_OPTIONS.map((l) => (
                    <option key={l} value={l}>
                      {l}
                    </option>
                  ))}
                  <option value="__custom">Other…</option>
                </select>
                {customTargetMode && (
                  <div className="btn-row" style={{ marginTop: 6 }}>
                    <input
                      type="text"
                      autoFocus
                      value={targetLang}
                      onChange={(e) => setTargetLang(e.target.value)}
                      onBlur={() => {
                        if (targetLang.trim()) saveTargetLang(targetLang);
                      }}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && targetLang.trim()) {
                          saveTargetLang(targetLang);
                          flash(`✓ Target language set to ${targetLang.trim()}`);
                        }
                      }}
                      placeholder="e.g. Brazilian Portuguese"
                    />
                    <button
                      type="button"
                      onClick={() => {
                        if (targetLang.trim()) {
                          saveTargetLang(targetLang);
                          flash(`✓ Target language set to ${targetLang.trim()}`);
                        }
                      }}
                      disabled={!targetLang.trim()}
                    >
                      Apply
                    </button>
                  </div>
                )}
              </label>

              <label>
                <span>
                  Custom vocabulary{" "}
                  <em className="muted">(one term per line)</em>
                </span>
                <textarea
                  value={vocabText}
                  onChange={(e) => setVocabText(e.target.value)}
                  placeholder={
                    "Colleague names, company jargon, acronyms\ne.g.\nKlaas\nDigiD\nOneTrueDutchie"
                  }
                  rows={5}
                  spellCheck={false}
                />
                <small>
                  Injected into Whisper <code>hotwords</code> &amp; prompt context
                  (or Deepgram keyterms). Updates live!
                  {activeModelObj && !activeModelObj.supports_keywords && (
                    <>
                      {" "}
                      <em>
                        Note: {activeModelObj.label} does not use custom hotwords.
                      </em>
                    </>
                  )}
                </small>
                <div style={{ marginTop: 8 }}>
                  <button
                    className="primary"
                    onClick={saveVocab}
                    disabled={savingVocab}
                  >
                    {savingVocab ? "Saving…" : "Save Vocabulary"}
                  </button>
                </div>
              </label>

              <div className="info-card" style={{ marginTop: 16 }}>
                <div className="overlay-reset-row">
                  <div>
                    <div className="card-title">Subtitle Overlay Position</div>
                    <div className="muted small">
                      Recenter the floating subtitles on your active display if it
                      ever moves off-screen after switching monitors.
                    </div>
                  </div>
                  <button type="button" onClick={resetOverlayPos}>
                    ⌖ Reset Position
                  </button>
                </div>
              </div>
            </>
          )}

          {tab === "cloud" && (
            <>
              <div className="info-card">
                Optional fallback when you are away from your private GPU server.
              </div>

              <label>
                <span>Speech-to-Text Engine</span>
                <select
                  value={sttProvider}
                  onChange={(e) => setSttProvider(e.target.value)}
                >
                  <option value="server">
                    Private GPU Server ({activeModelTitle} + Voiceprints)
                  </option>
                  <option value="deepgram">Deepgram Cloud (Nova-3)</option>
                </select>
              </label>

              <label>
                <span>LLM Backend (Translation / Summary / Chat)</span>
                <select
                  value={llmProvider}
                  onChange={(e) => setLlmProvider(e.target.value)}
                >
                  <option value="server">
                    Private GPU Server (Local GPU LLM — $0)
                  </option>
                  <option value="anthropic">
                    Anthropic Cloud (Claude Haiku 4.5)
                  </option>
                  <option value="openai">
                    Custom OpenAI-compatible (Ollama, OpenAI, vLLM…)
                  </option>
                </select>
              </label>

              {sttProvider === "deepgram" && (
                <label>
                  <span>
                    Deepgram API key
                    {settings?.deepgram_set && (
                      <em className="muted"> (currently set)</em>
                    )}
                  </span>
                  <input
                    type="password"
                    value={dg}
                    onChange={(e) => setDg(e.target.value)}
                    placeholder="dg_..."
                  />
                </label>
              )}

              {llmProvider === "anthropic" && (
                <label>
                  <span>
                    Anthropic API key
                    {settings?.anthropic_set && (
                      <em className="muted"> (currently set)</em>
                    )}
                  </span>
                  <input
                    type="password"
                    value={an}
                    onChange={(e) => setAn(e.target.value)}
                    placeholder="sk-ant-..."
                  />
                </label>
              )}

              {llmProvider === "openai" && (
                <label>
                  <span>OpenAI-compatible endpoint</span>
                  <input
                    type="text"
                    value={openaiBase}
                    onChange={(e) => setOpenaiBase(e.target.value)}
                    placeholder="https://api.openai.com/v1 or http://localhost:11434/v1"
                  />
                  <input
                    type="text"
                    value={openaiModel}
                    onChange={(e) => setOpenaiModel(e.target.value)}
                    placeholder="gpt-4o-mini · qwen3:4b"
                    style={{ marginTop: 6 }}
                  />
                  <input
                    type="password"
                    value={openaiKey}
                    onChange={(e) => setOpenaiKey(e.target.value)}
                    placeholder="API key (optional for local)"
                    style={{ marginTop: 6 }}
                  />
                </label>
              )}

              <div style={{ marginTop: 14 }}>
                <button
                  className="primary"
                  onClick={saveCloudKeys}
                  disabled={savingCloud}
                >
                  {savingCloud ? "Saving…" : "Save Fallback Providers"}
                </button>
              </div>
            </>
          )}
        </div>

        <div className="modal-actions">
          <button onClick={onClose}>Close</button>
        </div>
      </div>
    </div>
  );
}
