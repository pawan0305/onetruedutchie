"""Configuration for the OneTrueDutchie private GPU backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ServerConfig:
    host: str = os.environ.get("DUTCHIE_HOST", "0.0.0.0")
    port: int = int(os.environ.get("DUTCHIE_PORT", "18765"))
    api_token: str = os.environ.get("DUTCHIE_API_TOKEN", "")
    data_dir: Path = Path(os.environ.get("DUTCHIE_DATA_DIR", "/data"))
    models_dir: Path = Path(os.environ.get("DUTCHIE_MODELS_DIR", "/models"))

    # STT (faster-whisper on GPU)
    whisper_model: str = os.environ.get("WHISPER_MODEL", "deepdml/faster-whisper-large-v3-turbo-ct2")
    whisper_device: str = os.environ.get("WHISPER_DEVICE", "cuda")
    whisper_compute_type: str = os.environ.get("WHISPER_COMPUTE_TYPE", "int8")
    whisper_beam_size: int = int(os.environ.get("WHISPER_BEAM_SIZE", "5"))

    # Local LLM (llama-server OpenAI-compatible endpoint)
    llm_base_url: str = os.environ.get("LLM_BASE_URL", "http://dutchie-llm:18766/v1")
    llm_model_name: str = os.environ.get("LLM_MODEL_NAME", "local-gpu")
    llm_concurrency: int = int(os.environ.get("LLM_CONCURRENCY", "2"))

    # Streaming VAD & snappy sentence-boundary segmentation
    vad_threshold: float = float(os.environ.get("VAD_THRESHOLD", "0.45"))
    vad_min_silence_ms: int = int(os.environ.get("VAD_MIN_SILENCE_MS", "450"))
    vad_min_speech_ms: int = int(os.environ.get("VAD_MIN_SPEECH_MS", "250"))
    vad_soft_utterance_s: float = float(os.environ.get("VAD_SOFT_UTTERANCE_S", "3.8"))
    vad_max_utterance_s: float = float(os.environ.get("VAD_MAX_UTTERANCE_S", "6.5"))
    interim_interval_ms: int = int(os.environ.get("INTERIM_INTERVAL_MS", "350"))

    # Speaker fingerprinting thresholds (WeSpeaker ResNet34-LM cosine similarity)
    speaker_known_threshold: float = float(os.environ.get("SPEAKER_KNOWN_THRESHOLD", "0.62"))
    speaker_cluster_threshold: float = float(os.environ.get("SPEAKER_CLUSTER_THRESHOLD", "0.55"))
    speaker_split_threshold: float = float(os.environ.get("SPEAKER_SPLIT_THRESHOLD", "0.42"))
    speaker_min_voiced_s: float = float(os.environ.get("SPEAKER_MIN_VOICED_S", "0.75"))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "speakers.db"

    @property
    def silero_vad_path(self) -> Path:
        return self.models_dir / "silero_vad_v5.onnx"

    @property
    def wespeaker_path(self) -> Path:
        return self.models_dir / "wespeaker_en_voxceleb_resnet34_LM.onnx"


def load_config() -> ServerConfig:
    cfg = ServerConfig()
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    return cfg
