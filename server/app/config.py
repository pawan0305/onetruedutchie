"""Configuration and curated STT model presets for the OneTrueDutchie private GPU backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional


@dataclass(frozen=True)
class SttPreset:
    id: str
    label: str
    tier: str  # "ultra-fast" | "balanced" | "max-accuracy"
    backend: str  # "onnx-cpu" | "faster-whisper-cuda"
    model_name: str
    hf_repo: str
    device: str  # "cpu" | "cuda"
    compute_type: str  # "int8" | "int8_float16" | "float16"
    beam_size: int
    interim_interval_ms: int
    vram_mib_est: int
    llm_gpu_layers: int
    latency_est: str
    languages: str
    description: str
    supports_keywords: bool
    allow_word_timestamps: bool
    recommended: bool = False


DEFAULT_STT_PRESET = "whisper-turbo"

STT_PRESET_ORDER: List[str] = [
    "parakeet-v3",
    "whisper-turbo",
    "whisper-large-v3",
]


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "no", "off")


_GLOSSARY_STOPWORDS = frozenset({
    "mute", "unmute", "share", "share screen", "participants", "participant", "chat",
    "leave", "end", "record", "recording", "settings", "more", "reactions", "raise hand",
    "zoom", "microsoft teams", "teams", "google meet", "meet", "slack", "huddle",
    "video", "audio", "camera", "microphone", "screen", "window", "view", "gallery",
    "speaker", "you", "host", "co-host", "file", "edit", "help", "cancel", "ok", "save",
    "copy", "paste", "close", "open", "menu", "home", "back", "next", "loading",
})


def filter_glossary_terms(raw_terms: Iterable[str], max_terms: int = 30) -> List[str]:
    """Filter OCR/EventKit vocabulary hints aggressively to prevent UI-chrome hallucinations."""
    out: List[str] = []
    seen = set()
    for raw in raw_terms or []:
        t = " ".join(str(raw or "").strip().split())
        if not t or len(t) < 2 or len(t) > 48:
            continue
        low = t.lower()
        if low in _GLOSSARY_STOPWORDS:
            continue
        if "http://" in low or "https://" in low or "www." in low or "@" in low:
            continue
        if not any(ch.isalpha() for ch in t):
            continue
        if low in seen:
            continue
        seen.add(low)
        out.append(t)
        if len(out) >= max_terms:
            break
    return out


def build_stt_presets() -> Dict[str, SttPreset]:
    compute_override = os.environ.get("WHISPER_COMPUTE_TYPE", "").strip()
    gpu_compute = compute_override if compute_override in ("int8_float16", "float16", "int8") else "int8_float16"
    turbo_beam = max(1, min(5, _env_int("WHISPER_BEAM_SIZE", 2)))
    large_beam = max(1, min(3, _env_int("WHISPER_LARGE_BEAM_SIZE", 2)))

    return {
        "parakeet-v3": SttPreset(
            id="parakeet-v3",
            label="Parakeet TDT v3",
            tier="ultra-fast",
            backend="onnx-cpu",
            model_name="nemo-parakeet-tdt-0.6b-v3",
            hf_repo="istupakov/parakeet-tdt-0.6b-v3-onnx",
            device="cpu",
            compute_type="int8",
            beam_size=1,
            interim_interval_ms=350,
            vram_mib_est=0,
            llm_gpu_layers=_env_int("LLM_GPU_LAYERS_PARAKEET", 36),
            latency_est="~150 ms",
            languages="25 EU languages (NL, EN, DE, FR…)",
            description="Ultra-fast AVX-512 CPU ONNX with 0 MiB VRAM — frees full GPU for instant translation.",
            supports_keywords=False,
            allow_word_timestamps=True,
            recommended=False,
        ),
        "whisper-turbo": SttPreset(
            id="whisper-turbo",
            label="Whisper Large-v3 Turbo",
            tier="balanced",
            backend="faster-whisper-cuda",
            model_name="deepdml/faster-whisper-large-v3-turbo-ct2",
            hf_repo="deepdml/faster-whisper-large-v3-turbo-ct2",
            device=os.environ.get("WHISPER_DEVICE", "cuda"),
            compute_type=gpu_compute,
            beam_size=turbo_beam,
            interim_interval_ms=350,
            vram_mib_est=1350,
            llm_gpu_layers=_env_int("LLM_GPU_LAYERS_TURBO", 24),
            latency_est="~250 ms",
            languages="99+ languages (NL, EN, global)",
            description="Best balance of speed, Dutch/English accuracy, 99+ languages, and custom vocabulary.",
            supports_keywords=True,
            allow_word_timestamps=True,
            recommended=True,
        ),
        "whisper-large-v3": SttPreset(
            id="whisper-large-v3",
            label="Whisper Large-v3",
            tier="max-accuracy",
            backend="faster-whisper-cuda",
            model_name="Systran/faster-whisper-large-v3",
            hf_repo="Systran/faster-whisper-large-v3",
            device=os.environ.get("WHISPER_DEVICE", "cuda"),
            compute_type=gpu_compute,
            beam_size=large_beam,
            interim_interval_ms=650,
            vram_mib_est=2050,
            llm_gpu_layers=_env_int("LLM_GPU_LAYERS_LARGE", 10),
            latency_est="~650 ms",
            languages="99+ languages (NL, EN, global)",
            description="Maximum accuracy for heavy accents and rare languages; higher latency and VRAM.",
            supports_keywords=True,
            allow_word_timestamps=False,
            recommended=False,
        ),
    }


STT_PRESETS: Dict[str, SttPreset] = build_stt_presets()

_LEGACY_MODEL_ALIASES: Dict[str, str] = {
    "parakeet-v3": "parakeet-v3",
    "parakeet": "parakeet-v3",
    "nemo-parakeet-tdt-0.6b-v3": "parakeet-v3",
    "istupakov/parakeet-tdt-0.6b-v3-onnx": "parakeet-v3",
    "nvidia/parakeet-tdt-0.6b-v3": "parakeet-v3",
    "whisper-turbo": "whisper-turbo",
    "turbo": "whisper-turbo",
    "large-v3-turbo": "whisper-turbo",
    "deepdml/faster-whisper-large-v3-turbo-ct2": "whisper-turbo",
    "mobiuslabsgmbh/faster-whisper-large-v3-turbo": "whisper-turbo",
    "whisper-large-v3": "whisper-large-v3",
    "large-v3": "whisper-large-v3",
    "systran/faster-whisper-large-v3": "whisper-large-v3",
}


_LANG_NAME_TO_ISO: Dict[str, str] = {
    "dutch": "nl",
    "nederlands": "nl",
    "english": "en",
    "german": "de",
    "deutsch": "de",
    "french": "fr",
    "français": "fr",
    "spanish": "es",
    "español": "es",
    "italian": "it",
    "portuguese": "pt",
    "polish": "pl",
    "swedish": "sv",
    "danish": "da",
    "finnish": "fi",
    "czech": "cs",
    "slovak": "sk",
    "romanian": "ro",
    "hungarian": "hu",
    "bulgarian": "bg",
    "croatian": "hr",
    "slovene": "sl",
    "slovenian": "sl",
    "lithuanian": "lt",
    "latvian": "lv",
    "estonian": "et",
    "greek": "el",
    "ukrainian": "uk",
    "russian": "ru",
    "japanese": "ja",
    "korean": "ko",
    "chinese": "zh",
    "arabic": "ar",
    "hindi": "hi",
    "turkish": "tr",
}


def normalize_allowed_languages(values: Optional[Iterable[str]]) -> List[str]:
    """Normalize an optional list of language codes into deduplicated lowercase 2-letter ISO codes.

    Empty / None -> [] (unrestricted). Maps locale tags like 'nl-NL' or 'en_US' -> 'nl', 'en'
    and ignores wildcard values like 'auto', 'multi', 'all'.
    """
    if not values or isinstance(values, (str, bytes)):
        return []
    out: List[str] = []
    seen = set()
    for raw in values:
        if raw is None:
            continue
        code = str(raw).strip().lower()
        if not code or code in ("auto", "multi", "all"):
            continue
        if code in _LANG_NAME_TO_ISO:
            code = _LANG_NAME_TO_ISO[code]
        else:
            if "-" in code:
                code = code.split("-", 1)[0]
            if "_" in code:
                code = code.split("_", 1)[0]
            if code in _LANG_NAME_TO_ISO:
                code = _LANG_NAME_TO_ISO[code]
        if len(code) == 2 and code.isalpha() and code not in seen:
            seen.add(code)
            out.append(code)
    return out


def resolve_stt_preset_id(value: Optional[str], default: str = DEFAULT_STT_PRESET) -> Optional[str]:
    """Map preset ID or legacy model repo string to a canonical curated preset ID."""
    if not value or not value.strip():
        return default
    key = value.strip().lower()
    if key in STT_PRESETS:
        return key
    if key in _LEGACY_MODEL_ALIASES:
        return _LEGACY_MODEL_ALIASES[key]
    return None


def get_stt_preset(value: Optional[str], fallback: str = DEFAULT_STT_PRESET) -> SttPreset:
    pid = resolve_stt_preset_id(value, default=fallback)
    if pid and pid in STT_PRESETS:
        return STT_PRESETS[pid]
    return STT_PRESETS[fallback]


def is_preset_cached(preset: SttPreset, models_dir: Path) -> bool:
    if preset.backend == "onnx-cpu":
        local_dir = models_dir / "onnx-asr" / preset.id
        return (local_dir / "encoder-model.int8.onnx").exists() and (
            (local_dir / "decoder_joint-model.int8.onnx").exists()
            or (local_dir / "decoder-joint-model.int8.onnx").exists()
        )
    # faster-whisper / HuggingFace hub cache layout under models_dir / "whisper"
    repo_dir = models_dir / "whisper" / f"models--{preset.hf_repo.replace('/', '--')}"
    snapshots = repo_dir / "snapshots"
    if not snapshots.is_dir():
        return False
    for snap in snapshots.iterdir():
        if snap.is_dir() and (snap / "model.bin").exists():
            return True
    return False


def _initial_preset_id() -> str:
    env_preset = os.environ.get("STT_PRESET", "").strip()
    if env_preset:
        pid = resolve_stt_preset_id(env_preset)
        if pid:
            return pid
    env_model = os.environ.get("WHISPER_MODEL", "").strip()
    if env_model:
        pid = resolve_stt_preset_id(env_model)
        if pid:
            return pid
    return DEFAULT_STT_PRESET


@dataclass(frozen=True)
class ServerConfig:
    host: str = os.environ.get("DUTCHIE_HOST", "0.0.0.0")
    port: int = int(os.environ.get("DUTCHIE_PORT", "18765"))
    api_token: str = os.environ.get("DUTCHIE_API_TOKEN", "")
    data_dir: Path = Path(os.environ.get("DUTCHIE_DATA_DIR", "/data"))
    models_dir: Path = Path(os.environ.get("DUTCHIE_MODELS_DIR", "/models"))

    # On-demand GPU lifecycle: auto-unload STT + LLM after N seconds idle -> 0 MiB VRAM!
    gpu_idle_unload_s: int = int(os.environ.get("GPU_IDLE_UNLOAD_S", "180"))
    # Longer safety idle timeout while an active meeting WebSocket is streaming audio (default 15 min)
    active_session_idle_unload_s: int = int(os.environ.get("ACTIVE_SESSION_IDLE_UNLOAD_S", "900"))

    # STT preset & defaults (isolated child worker -> 0 MiB VRAM & 0 MB model RAM when sleeping)
    stt_preset: str = _initial_preset_id()
    whisper_model: str = os.environ.get("WHISPER_MODEL", "deepdml/faster-whisper-large-v3-turbo-ct2")
    whisper_device: str = os.environ.get("WHISPER_DEVICE", "cuda")
    whisper_compute_type: str = os.environ.get("WHISPER_COMPUTE_TYPE", "int8_float16")
    whisper_beam_size: int = int(os.environ.get("WHISPER_BEAM_SIZE", "2"))
    stt_cpu_threads: int = int(os.environ.get("STT_CPU_THREADS", "6"))

    # Local LLM (managed llama-server CUDA subprocess — 0 MiB VRAM when idle!)
    llm_bin: str = os.environ.get("LLM_BIN", "/opt/llama/llama-server")
    llm_model_file: str = os.environ.get("LLM_MODEL_FILE", "Qwen3-4B-Instruct-2507-IQ4_XS.gguf")
    llm_model_name: str = os.environ.get("LLM_MODEL_NAME", "Qwen3-4B-Instruct-2507")
    llm_port: int = int(os.environ.get("LLM_PORT", "18766"))
    llm_gpu_layers: int = int(os.environ.get("LLM_GPU_LAYERS", "24"))
    llm_ctx_size: int = int(os.environ.get("LLM_CTX_SIZE", "12288"))
    llm_parallel: int = int(os.environ.get("LLM_PARALLEL", "2"))
    llm_threads: int = int(os.environ.get("LLM_THREADS", "6"))
    llm_base_url: str = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:18766/v1")
    llm_concurrency: int = int(os.environ.get("LLM_CONCURRENCY", "2"))
    llm_spec_type: str = os.environ.get("LLM_SPEC_TYPE", "ngram-mod").strip()
    llm_spec_ngram_match: int = _env_int("LLM_SPEC_NGRAM_MATCH", 24)
    llm_spec_ngram_min: int = _env_int("LLM_SPEC_NGRAM_MIN", 48)
    llm_spec_ngram_max: int = _env_int("LLM_SPEC_NGRAM_MAX", 64)
    llm_cache_reuse: int = _env_int("LLM_CACHE_REUSE", 256)

    # Streaming VAD & snappy sentence-boundary segmentation + Smart Turn v3 (Dutch SOV fix)
    vad_threshold: float = float(os.environ.get("VAD_THRESHOLD", "0.45"))
    vad_min_silence_ms: int = int(os.environ.get("VAD_MIN_SILENCE_MS", "450"))
    vad_smart_max_silence_ms: int = _env_int("VAD_SMART_MAX_SILENCE_MS", 1400)
    vad_min_speech_ms: int = int(os.environ.get("VAD_MIN_SPEECH_MS", "160"))
    vad_soft_utterance_s: float = float(os.environ.get("VAD_SOFT_UTTERANCE_S", "3.8"))
    vad_max_utterance_s: float = float(os.environ.get("VAD_MAX_UTTERANCE_S", "7.5"))
    interim_interval_ms: int = int(os.environ.get("INTERIM_INTERVAL_MS", "350"))
    smart_turn_enabled: bool = _env_bool("SMART_TURN_ENABLED", True)
    smart_turn_threshold: float = float(os.environ.get("SMART_TURN_THRESHOLD", "0.50"))
    smart_turn_intra_threads: int = _env_int("SMART_TURN_INTRA_THREADS", 2)

    # Ungated CPU ONNX multilingual text embedder (0 MiB VRAM fallback for /v1/embed)
    embed_model_repo: str = os.environ.get("EMBED_MODEL_REPO", "Xenova/multilingual-e5-small").strip()
    embed_intra_threads: int = _env_int("EMBED_INTRA_THREADS", 3)
    embed_idle_unload_s: int = _env_int("EMBED_IDLE_UNLOAD_S", 300)

    # Confidence-gated live transcript repair (v2.1.0)
    auto_repair_enabled: bool = _env_bool("AUTO_REPAIR_ENABLED", True)
    repair_low_prob_whisper: float = float(os.environ.get("REPAIR_LOW_PROB_WHISPER", "0.55"))
    repair_low_prob_tdt: float = float(os.environ.get("REPAIR_LOW_PROB_TDT", "0.60"))
    repair_low_avg_logprob: float = float(os.environ.get("REPAIR_LOW_AVG_LOGPROB", "-0.55"))

    # Speaker fingerprinting (WeSpeaker ONNX on CPU, 0 MiB VRAM)
    speaker_model: str = os.environ.get("SPEAKER_MODEL", "wespeaker_en_voxceleb_resnet293_LM.onnx")
    speaker_intra_threads: int = int(os.environ.get("SPEAKER_INTRA_THREADS", "3"))
    speaker_known_threshold: float = float(os.environ.get("SPEAKER_KNOWN_THRESHOLD", "0.52"))
    speaker_cluster_threshold: float = float(os.environ.get("SPEAKER_CLUSTER_THRESHOLD", "0.42"))
    speaker_merge_threshold: float = float(os.environ.get("SPEAKER_MERGE_THRESHOLD", "0.44"))
    speaker_short_threshold: float = float(os.environ.get("SPEAKER_SHORT_THRESHOLD", "0.28"))
    speaker_split_threshold: float = float(os.environ.get("SPEAKER_SPLIT_THRESHOLD", "0.36"))
    speaker_min_voiced_s: float = float(os.environ.get("SPEAKER_MIN_VOICED_S", "0.75"))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "speakers.db"

    @property
    def silero_vad_path(self) -> Path:
        return self.models_dir / "silero_vad_v5.onnx"

    @property
    def smart_turn_path(self) -> Path:
        return self.models_dir / "smart_turn_v3.2.onnx"

    @property
    def embed_dir(self) -> Path:
        return self.models_dir / "embed"

    @property
    def wespeaker_path(self) -> Path:
        return self.models_dir / self.speaker_model

    @property
    def llm_model_path(self) -> Path:
        return self.models_dir / "llm" / self.llm_model_file

    @property
    def onnx_asr_dir(self) -> Path:
        return self.models_dir / "onnx-asr"


def load_config() -> ServerConfig:
    global STT_PRESETS
    STT_PRESETS = build_stt_presets()
    cfg = ServerConfig()
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    cfg.onnx_asr_dir.mkdir(parents=True, exist_ok=True)
    cfg.embed_dir.mkdir(parents=True, exist_ok=True)
    return cfg
