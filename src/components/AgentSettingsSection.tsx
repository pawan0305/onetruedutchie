import { useEffect, useMemo, useState } from "react";
import { api } from "../lib/tauri";
import type {
  ContextFolderInfo,
  CopilotCliStatus,
  McpConnectorConfig,
  McpConnectorPreset,
  McpConnectorTestResult,
  ModelOption,
  SettingsView,
} from "../lib/types";
import {
  CheckIcon,
  CopyIcon,
  FolderIcon,
  PlugIcon,
  PlusIcon,
  RefreshIcon,
  ShieldIcon,
  TrashIcon,
} from "./Icons";

interface Props {
  settings: SettingsView | null;
  onSettingsChanged: (s: SettingsView) => void;
  onFlash: (msg: string) => void;
  onError: (msg: string) => void;
}

const PRESET_DEFAULTS: Record<
  McpConnectorPreset,
  { name: string; kind: "http" | "stdio"; urlOrCmd: string; args: string; hint: string }
> = {
  m365_web: {
    name: "Microsoft 365 Web (Outlook + Teams)",
    kind: "stdio",
    urlOrCmd: "npx",
    args: "-y @softeria/ms-365-mcp-server --read-only",
    hint: "Requires IT-approved Entra ID delegated Mail.Read / Chat.Read (or org HTTP MCP URL).",
  },
  slack: {
    name: "Slack (Read-Only)",
    kind: "http",
    urlOrCmd: "https://your-slack-mcp.example/mcp",
    args: "",
    hint: "Connect a workspace-approved read-only Slack MCP endpoint.",
  },
  notion: {
    name: "Notion (Read-Only)",
    kind: "http",
    urlOrCmd: "https://your-notion-mcp.example/mcp",
    args: "",
    hint: "Connect a read-only Notion MCP endpoint.",
  },
  linear: {
    name: "Linear (Read-Only)",
    kind: "http",
    urlOrCmd: "https://your-linear-mcp.example/mcp",
    args: "",
    hint: "Connect a read-only Linear MCP endpoint.",
  },
  custom: {
    name: "Custom MCP",
    kind: "http",
    urlOrCmd: "https://",
    args: "",
    hint: "Only read-only tools are allowed; write/send/exec tools are blocked automatically.",
  },
};

export function AgentSettingsSection({
  settings,
  onSettingsChanged,
  onFlash,
  onError,
}: Props) {
  const [liveProvider, setLiveProvider] = useState(
    settings?.llm_live_provider || "server",
  );
  const [agentProvider, setAgentProvider] = useState(
    settings?.agent_provider || "server",
  );
  const [agentModel, setAgentModel] = useState(settings?.agent_model || "");
  const [copilotHost, setCopilotHost] = useState(settings?.copilot_host || "");
  const [models, setModels] = useState<ModelOption[]>([]);
  const [modelFilter, setModelFilter] = useState("");
  const [customModelMode, setCustomModelMode] = useState(false);
  const [fetchingModels, setFetchingModels] = useState(false);
  const [cliStatus, setCliStatus] = useState<CopilotCliStatus | null>(null);
  const [checkingCli, setCheckingCli] = useState(false);

  // Context folders
  const [folders, setFolders] = useState<ContextFolderInfo[]>([]);
  const [folderInput, setFolderInput] = useState("");
  const [reindexing, setReindexing] = useState(false);

  // MCP connectors
  const [addingConnector, setAddingConnector] = useState(false);
  const [connPreset, setConnPreset] = useState<McpConnectorPreset>("m365_web");
  const [connName, setConnName] = useState(PRESET_DEFAULTS.m365_web.name);
  const [connKind, setConnKind] = useState<"http" | "stdio">("stdio");
  const [connUrlOrCmd, setConnUrlOrCmd] = useState(PRESET_DEFAULTS.m365_web.urlOrCmd);
  const [connArgs, setConnArgs] = useState(PRESET_DEFAULTS.m365_web.args);
  const [connToken, setConnToken] = useState("");
  const [testingId, setTestingId] = useState<string | null>(null);
  const [testResults, setTestResults] = useState<Record<string, McpConnectorTestResult>>({});

  useEffect(() => {
    api.getContextFolders().then(setFolders).catch(() => {});
  }, []);

  useEffect(() => {
    if (agentProvider === "copilot_sdk") {
      setCheckingCli(true);
      api
        .checkCopilotCliStatus(copilotHost.trim() || undefined)
        .then(setCliStatus)
        .catch(() => setCliStatus(null))
        .finally(() => setCheckingCli(false));
    }
  }, [agentProvider, copilotHost]);

  const saveRouting = async (patch: {
    llmLiveProvider?: string;
    agentProvider?: string;
    agentModel?: string;
    copilotHost?: string;
  }) => {
    try {
      const next = await api.setAgentSettings(patch);
      onSettingsChanged(next);
      onFlash("Agent routing updated");
    } catch (err) {
      onError(`agent settings: ${err}`);
    }
  };

  const fetchModels = async () => {
    setFetchingModels(true);
    try {
      const list = await api.fetchAgentModels({
        provider: agentProvider,
        copilotHost: copilotHost.trim() || undefined,
      });
      setModels(list);
      setCustomModelMode(false);
      onFlash(`Loaded ${list.length} model${list.length === 1 ? "" : "s"}`);
    } catch (err) {
      onError(`fetch models: ${err}`);
    } finally {
      setFetchingModels(false);
    }
  };

  const checkCli = async () => {
    setCheckingCli(true);
    try {
      const st = await api.checkCopilotCliStatus(copilotHost.trim() || undefined);
      setCliStatus(st);
    } catch (err) {
      onError(`copilot cli: ${err}`);
    } finally {
      setCheckingCli(false);
    }
  };

  const copyCmd = async (cmd: string) => {
    try {
      await navigator.clipboard.writeText(cmd);
      onFlash("Copied command");
    } catch {
      onError("Clipboard copy failed");
    }
  };

  const addFolder = async () => {
    const clean = folderInput.trim();
    if (!clean) return;
    try {
      const info = await api.addContextFolder(clean);
      setFolders((prev) => [...prev.filter((f) => f.path !== info.path), info]);
      setFolderInput("");
      onSettingsChanged(await api.getSettings());
      onFlash(`Indexed ${info.doc_count} doc${info.doc_count === 1 ? "" : "s"}`);
    } catch (err) {
      onError(`add folder: ${err}`);
    }
  };

  const removeFolder = async (path: string) => {
    try {
      onSettingsChanged(await api.removeContextFolder(path));
      setFolders((prev) => prev.filter((f) => f.path !== path));
    } catch (err) {
      onError(`remove folder: ${err}`);
    }
  };

  const reindexFolders = async () => {
    setReindexing(true);
    try {
      const res = await api.reindexContextFolders();
      setFolders(await api.getContextFolders());
      onFlash(`Indexed ${res.doc_count} docs (${res.chunk_count} chunks)`);
    } catch (err) {
      onError(`reindex: ${err}`);
    } finally {
      setReindexing(false);
    }
  };

  const applyPreset = (p: McpConnectorPreset) => {
    setConnPreset(p);
    const d = PRESET_DEFAULTS[p];
    setConnName(d.name);
    setConnKind(d.kind);
    setConnUrlOrCmd(d.urlOrCmd);
    setConnArgs(d.args);
    setConnToken("");
  };

  const saveConnector = async () => {
    const cleanName = connName.trim();
    const cleanUrl = connUrlOrCmd.trim();
    if (!cleanName || !cleanUrl) return;
    try {
      const argsList = connArgs
        .split(/\s+/)
        .map((s) => s.trim())
        .filter(Boolean);
      const next = await api.upsertMcpConnector({
        name: cleanName,
        kind: connKind,
        preset: connPreset,
        urlOrCmd: cleanUrl,
        args: argsList,
        authToken: connToken.trim() || undefined,
        enabled: true,
      });
      onSettingsChanged(next);
      setConnToken("");
      setAddingConnector(false);
      onFlash("Connector added");
    } catch (err) {
      onError(`connector: ${err}`);
    }
  };

  const toggleConnector = async (c: McpConnectorConfig) => {
    try {
      const next = await api.upsertMcpConnector({
        id: c.id,
        name: c.name,
        kind: c.kind,
        preset: c.preset,
        urlOrCmd: c.url_or_cmd,
        args: c.args,
        // Omit authToken so Rust preserves the existing stored secret.
        enabled: !c.enabled,
      });
      onSettingsChanged(next);
    } catch (err) {
      onError(`connector: ${err}`);
    }
  };

  const testConnector = async (id: string) => {
    setTestingId(id);
    try {
      const res = await api.testMcpConnector(id);
      setTestResults((prev) => ({ ...prev, [id]: res }));
      if (res.ok) {
        onFlash(`${res.read_only_tools.length} read-only tools ready`);
      } else {
        onError(res.error || "Connection failed");
      }
    } catch (err) {
      onError(`test connector: ${err}`);
    } finally {
      setTestingId(null);
    }
  };

  const filteredModels = useMemo(() => {
    const q = modelFilter.trim().toLowerCase();
    if (!q) return models;
    return models.filter(
      (m) =>
        m.id.toLowerCase().includes(q) ||
        m.label.toLowerCase().includes(q),
    );
  }, [models, modelFilter]);

  const isExternalAgent = agentProvider !== "server";
  const loginCmd = copilotHost.trim()
    ? `copilot login --host ${copilotHost.trim()}`
    : "copilot login";
  const connectors = settings?.mcp_connectors ?? [];

  return (
    <>
      <div className="settings-group">
        <div className="settings-group-title">Personal Agent Model Routing</div>

        <div className="settings-row">
          <div>
            <div className="sr-label">Live Captions &amp; Translation</div>
            <div className="sr-sub">Runs continuously — keep on Private Server for zero quota burn.</div>
          </div>
          <select
            className="sr-select"
            value={liveProvider}
            onChange={(e) => {
              setLiveProvider(e.target.value);
              saveRouting({ llmLiveProvider: e.target.value });
            }}
          >
            <option value="server">Private Server (Recommended)</option>
            <option value="openai">OpenAI-compatible</option>
            <option value="anthropic">Anthropic</option>
          </select>
        </div>

        <div className="settings-row">
          <div>
            <div className="sr-label">Agent, Rescue &amp; Summaries</div>
            <div className="sr-sub">Used for ⌘⇧Space Rescue, Ask, Recipes, and uncertain-word escalation.</div>
          </div>
          <select
            className="sr-select"
            value={agentProvider}
            onChange={(e) => {
              setAgentProvider(e.target.value);
              setModels([]);
              saveRouting({ agentProvider: e.target.value });
            }}
          >
            <option value="server">Private Server (100% Private)</option>
            <option value="openai">Company Gateway (OpenAI-compatible)</option>
            <option value="copilot_sdk">GitHub Copilot CLI (GHE SSO)</option>
            <option value="anthropic">Anthropic</option>
          </select>
        </div>

        {isExternalAgent && (
          <div className="gov-banner">
            <ShieldIcon size={14} className="amber-icon" />
            <span>
              <strong>External Endpoint Active:</strong> Audio, voiceprints, and live captions stay on your private server. Summaries, Rescue queries, and escalated repairs send text to your configured endpoint (subject to company IT policy). Override per call via <code>⋯ → Keep 100% local</code>.
            </span>
          </div>
        )}

        {agentProvider === "copilot_sdk" && (
          <div className="connector-card">
            <label className="field-label">
              <span>GitHub Enterprise / Copilot Host</span>
              <input
                type="text"
                value={copilotHost}
                onChange={(e) => setCopilotHost(e.target.value)}
                onBlur={() => saveRouting({ copilotHost: copilotHost.trim() })}
                placeholder="your-tenant.ghe.com (or github.com)"
                autoComplete="off"
              />
            </label>
            <div className="cli-status-row">
              <span
                className={`sb-status-dot ${
                  cliStatus?.authenticated ? "ok" : cliStatus?.installed ? "cloud" : "idle"
                }`}
              />
              <span className="sr-sub" style={{ margin: 0 }}>
                {checkingCli
                  ? "Checking official Copilot CLI…"
                  : cliStatus?.authenticated
                    ? `Signed in (${cliStatus.version || "ready"})`
                    : cliStatus?.installed
                      ? "CLI installed — run login command to authenticate"
                      : "Official Copilot CLI not found in PATH"}
              </span>
              <div className="btn-row-tight" style={{ marginLeft: "auto" }}>
                <button type="button" className="btn-ghost-xs" onClick={checkCli}>
                  Check
                </button>
                <button
                  type="button"
                  className="btn-ghost-xs"
                  onClick={() => copyCmd(loginCmd)}
                  title={loginCmd}
                >
                  <CopyIcon size={11} />
                  <span>Copy login</span>
                </button>
              </div>
            </div>
          </div>
        )}

        {agentProvider !== "server" && (
          <div className="connector-card">
            <div className="model-picker-head">
              <span className="sr-label">Model</span>
              <div className="btn-row-tight">
                <button
                  type="button"
                  className="btn-ghost-xs"
                  onClick={() => setCustomModelMode((v) => !v)}
                >
                  {customModelMode ? "Pick from list" : "Custom ID…"}
                </button>
                <button
                  type="button"
                  className="btn-ghost-xs"
                  disabled={fetchingModels}
                  onClick={fetchModels}
                >
                  <RefreshIcon size={11} className={fetchingModels ? "spin" : undefined} />
                  <span>{fetchingModels ? "Loading…" : "Fetch Models"}</span>
                </button>
              </div>
            </div>

            {customModelMode || models.length === 0 ? (
              <div className="vocab-add-row">
                <input
                  type="text"
                  value={agentModel}
                  onChange={(e) => setAgentModel(e.target.value)}
                  placeholder="Enter model ID or click Fetch Models…"
                />
                <button
                  type="button"
                  className="btn-accent-xs"
                  onClick={() => saveRouting({ agentModel: agentModel.trim() })}
                >
                  Apply
                </button>
              </div>
            ) : (
              <div className="model-combo">
                <input
                  type="text"
                  placeholder="Filter tenant-permitted models…"
                  value={modelFilter}
                  onChange={(e) => setModelFilter(e.target.value)}
                />
                <div className="model-combo-list scroll">
                  {filteredModels.map((m) => {
                    const active = agentModel === m.id;
                    return (
                      <button
                        key={m.id}
                        type="button"
                        className={`model-combo-row${active ? " active" : ""}`}
                        onClick={() => {
                          setAgentModel(m.id);
                          saveRouting({ agentModel: m.id });
                        }}
                      >
                        <span>{m.label || m.id}</span>
                        <span className="model-combo-meta">
                          {m.tier && <span className="ro-pill">{m.tier}</span>}
                          {active && <CheckIcon size={12} className="menu-check" />}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      <div className="settings-group">
        <div className="settings-group-title">Read-Only Personal Context Connectors</div>

        <div className="connector-row-flat">
          <div>
            <div className="sr-label">Meetings &amp; Slides</div>
            <div className="sr-sub">Local SQLite, FTS5, and semantic vectors.</div>
          </div>
          <span className="ro-pill ok">Built-in · On</span>
        </div>

        <div className="connector-card">
          <div className="model-picker-head">
            <div className="sr-label-inline">
              <FolderIcon size={13} />
              <span>Local Context Folders</span>
            </div>
            {folders.length > 0 && (
              <button
                type="button"
                className="btn-ghost-xs"
                disabled={reindexing}
                onClick={reindexFolders}
              >
                <RefreshIcon size={11} className={reindexing ? "spin" : undefined} />
                <span>{reindexing ? "Indexing…" : "Reindex"}</span>
              </button>
            )}
          </div>
          <div className="sr-sub">
            Index project notes, docs, or exported emails locally — zero IT wait.
          </div>
          <div className="vocab-add-row">
            <input
              type="text"
              value={folderInput}
              onChange={(e) => setFolderInput(e.target.value)}
              placeholder="/Users/you/Documents/ProjectNotes"
              onKeyDown={(e) => {
                if (e.key === "Enter") addFolder();
              }}
            />
            <button type="button" className="btn-accent-xs" onClick={addFolder}>
              Add
            </button>
          </div>
          {folders.map((f) => (
            <div key={f.path} className="folder-item-row">
              <span className="folder-path">{f.path}</span>
              <span className="sr-sub" style={{ margin: 0 }}>
                {f.doc_count} docs · {f.chunk_count} chunks
              </span>
              <button
                type="button"
                className="icon-ghost"
                onClick={() => removeFolder(f.path)}
                aria-label="Remove folder"
              >
                <TrashIcon size={11} />
              </button>
            </div>
          ))}
        </div>

        {connectors.map((c) => {
          const testRes = testResults[c.id];
          return (
            <div key={c.id} className="connector-card">
              <div className="model-picker-head">
                <div className="sr-label-inline">
                  <PlugIcon size={13} />
                  <span>{c.name}</span>
                  <span className="ro-pill">Read-only</span>
                </div>
                <div className="btn-row-tight">
                  <button
                    type="button"
                    className="btn-ghost-xs"
                    disabled={testingId === c.id}
                    onClick={() => testConnector(c.id)}
                  >
                    {testingId === c.id ? "Testing…" : "Test Tools"}
                  </button>
                  <label className="switch">
                    <input
                      type="checkbox"
                      checked={c.enabled}
                      onChange={() => toggleConnector(c)}
                    />
                    <span className="slider" />
                  </label>
                  <button
                    type="button"
                    className="icon-ghost"
                    onClick={async () => {
                      onSettingsChanged(await api.deleteMcpConnector(c.id));
                    }}
                    aria-label="Delete connector"
                  >
                    <TrashIcon size={12} />
                  </button>
                </div>
              </div>
              <div className="connector-sub-mono">
                {c.kind.toUpperCase()} · {c.url_or_cmd}
              </div>
              {testRes && (
                <div className="tool-audit-row">
                  <span className="ro-pill ok">
                    {testRes.read_only_tools.length} read allowed
                  </span>
                  {testRes.blocked_write_tools.length > 0 && (
                    <span className="ro-pill blocked">
                      {testRes.blocked_write_tools.length} write blocked
                    </span>
                  )}
                </div>
              )}
            </div>
          );
        })}

        {addingConnector ? (
          <div className="connector-card">
            <div className="preset-row">
              {(["m365_web", "slack", "notion", "linear", "custom"] as McpConnectorPreset[]).map(
                (p) => (
                  <button
                    key={p}
                    type="button"
                    className={`sb-chip${connPreset === p ? " active" : ""}`}
                    onClick={() => applyPreset(p)}
                  >
                    {p === "m365_web" ? "M365 Web (Mail+Teams)" : p}
                  </button>
                ),
              )}
            </div>
            <div className="sr-sub">{PRESET_DEFAULTS[connPreset].hint}</div>
            <label className="field-label">
              <span>Name</span>
              <input value={connName} onChange={(e) => setConnName(e.target.value)} />
            </label>
            <div className="settings-row" style={{ padding: "2px 0", border: "none" }}>
              <span className="sr-label">Transport</span>
              <select
                className="sr-select"
                value={connKind}
                onChange={(e) => setConnKind(e.target.value as "http" | "stdio")}
              >
                <option value="http">HTTP / HTTPS (Streamable)</option>
                <option value="stdio">Local stdio command</option>
              </select>
            </div>
            <label className="field-label">
              <span>{connKind === "http" ? "HTTPS URL" : "Command"}</span>
              <input
                value={connUrlOrCmd}
                onChange={(e) => setConnUrlOrCmd(e.target.value)}
                placeholder={connKind === "http" ? "https://..." : "npx"}
              />
            </label>
            {connKind === "stdio" ? (
              <label className="field-label">
                <span>Arguments</span>
                <input
                  value={connArgs}
                  onChange={(e) => setConnArgs(e.target.value)}
                />
              </label>
            ) : (
              <label className="field-label">
                <span>Bearer Token (optional)</span>
                <input
                  type="password"
                  value={connToken}
                  onChange={(e) => setConnToken(e.target.value)}
                  placeholder="Stored locally (0600)"
                />
              </label>
            )}
            <div className="btn-row-tight">
              <button type="button" className="btn-accent-xs" onClick={saveConnector}>
                Save Connector
              </button>
              <button
                type="button"
                className="btn-ghost-xs"
                onClick={() => setAddingConnector(false)}
              >
                Cancel
              </button>
            </div>
          </div>
        ) : (
          <button
            type="button"
            className="btn-ghost-sm"
            style={{ alignSelf: "flex-start" }}
            onClick={() => setAddingConnector(true)}
          >
            <PlusIcon size={13} />
            <span>Add Read-Only MCP Connector</span>
          </button>
        )}

        <div className="trust-footer">
          Live speech is treated as untrusted data. All connectors are strictly{" "}
          <strong>Read-Only</strong> — the agent can never send emails, post to Teams, or edit files.
        </div>
      </div>
    </>
  );
}
