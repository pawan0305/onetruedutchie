import type { SttModelInfo } from "./types";

/**
 * Curated fallback metadata for speed/accuracy presets.
 * Live server responses override `cached` and timing estimates when connected.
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
    languages: "25 European languages",
    description:
      "Fastest response time. Ideal for quick English/Dutch check-ins when battery or latency matters most.",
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
    languages: "99+ languages",
    description:
      "Best balance of speed, Dutch/English code-switching, and custom vocabulary.",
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
    languages: "99+ languages",
    description:
      "Highest accuracy for heavy accents, crosstalk, or dense technical terminology.",
    supports_keywords: true,
    cached: true,
    recommended: false,
  },
];

export const DEFAULT_STT_PRESET_ID = "whisper-turbo";

export function shortModelLabel(
  presetOrName: string | undefined | null,
): string {
  if (!presetOrName) return "Balanced";
  const s = presetOrName.trim().toLowerCase();
  if (!s) return "Balanced";
  if (s.includes("parakeet")) return "Fast";
  if (s.includes("turbo")) return "Balanced";
  if (s.includes("large-v3") || s.includes("large_v3")) return "Accurate";
  if (s.includes("medium")) return "Medium";
  if (s.includes("small")) return "Small";
  const last = presetOrName.split("/").pop() || presetOrName;
  return last.length > 14 ? `${last.slice(0, 13)}…` : last;
}

export function tierMeta(tier: string): { label: string; cls: string } {
  switch (tier) {
    case "ultra-fast":
      return { label: "Fast", cls: "tier-fast" };
    case "balanced":
      return { label: "Balanced", cls: "tier-balanced" };
    case "max-accuracy":
      return { label: "Max Accuracy", cls: "tier-accurate" };
    default:
      return { label: tier || "Standard", cls: "tier-balanced" };
  }
}

export function formatVram(vramMib: number): string {
  if (!vramMib || vramMib <= 0) return "CPU only";
  return `~${(vramMib / 1024).toFixed(1)} GB VRAM`;
}
