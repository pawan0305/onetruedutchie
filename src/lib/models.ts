import type { SttModelInfo } from "./types";

/**
 * Curated fallback metadata for the private server's STT presets.
 * Live server responses (`GET /v1/stt/models` and `GET /v1/health`) override
 * `cached`, `vram_mib_est`, etc. whenever connected.
 */
export const DEFAULT_STT_MODELS: SttModelInfo[] = [
  {
    id: "parakeet-v3",
    label: "Parakeet TDT v3",
    tier: "ultra-fast",
    backend: "onnx-cpu",
    model_name: "nemo-parakeet-tdt-0.6b-v3",
    vram_mib_est: 0,
    latency_est: "~150 ms",
    languages: "25 EU languages (NL, EN, DE, FR…)",
    description:
      "Ultra-fast INT8 CPU model — leaves 100% of GPU VRAM free for instant local translation.",
    supports_keywords: false,
    cached: false,
    recommended: false,
  },
  {
    id: "whisper-turbo",
    label: "Whisper Large-v3 Turbo",
    tier: "balanced",
    backend: "faster-whisper-cuda",
    model_name: "deepdml/faster-whisper-large-v3-turbo-ct2",
    vram_mib_est: 1350,
    latency_est: "~250 ms",
    languages: "99+ languages (NL, EN, global)",
    description:
      "Best all-around balance of speed, Dutch/English accuracy, code-switching, and custom vocabulary.",
    supports_keywords: true,
    cached: true,
    recommended: true,
  },
  {
    id: "whisper-large-v3",
    label: "Whisper Large-v3",
    tier: "max-accuracy",
    backend: "faster-whisper-cuda",
    model_name: "Systran/faster-whisper-large-v3",
    vram_mib_est: 2050,
    latency_est: "~650 ms",
    languages: "99+ languages (NL, EN, global)",
    description:
      "Full 32-layer decoder for heavy accents or tough jargon when maximum accuracy beats latency.",
    supports_keywords: true,
    cached: true,
    recommended: false,
  },
];

export const DEFAULT_STT_PRESET_ID = "whisper-turbo";

export function shortModelLabel(
  presetOrName: string | undefined | null,
): string {
  if (!presetOrName) return "Turbo";
  const s = presetOrName.trim().toLowerCase();
  if (!s) return "Turbo";
  if (s.includes("parakeet")) return "Parakeet v3";
  if (s.includes("turbo")) return "Turbo";
  if (s.includes("large-v3") || s.includes("large_v3")) return "Large-v3";
  if (s.includes("medium")) return "Medium";
  if (s.includes("small")) return "Small";
  const last = presetOrName.split("/").pop() || presetOrName;
  return last.length > 16 ? `${last.slice(0, 15)}…` : last;
}

export function tierMeta(tier: string): { icon: string; label: string; cls: string } {
  switch (tier) {
    case "ultra-fast":
      return { icon: "⚡", label: "Ultra-Fast", cls: "tier-fast" };
    case "balanced":
      return { icon: "⚖", label: "Balanced", cls: "tier-balanced" };
    case "max-accuracy":
      return { icon: "🎯", label: "Max Accuracy", cls: "tier-accurate" };
    default:
      return { icon: "●", label: tier || "Standard", cls: "tier-balanced" };
  }
}

export function formatVram(vramMib: number): string {
  if (!vramMib || vramMib <= 0) return "0 GB VRAM (CPU)";
  return `~${(vramMib / 1024).toFixed(1)} GB VRAM`;
}
