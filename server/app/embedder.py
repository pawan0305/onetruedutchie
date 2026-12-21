"""Ungated multilingual text embedder (Xenova/multilingual-e5-small INT8 ONNX, CPU, 0 MiB VRAM).

Lazy-loads on first POST /v1/embed request and auto-unloads after `idle_unload_s` so container
RAM stays lean. Uses HuggingFace `tokenizers` + `onnxruntime` CPUExecutionProvider (MIT license,
ungated, 384-dim L2-normalized vectors).
"""

from __future__ import annotations

import logging
import threading
import time
import urllib.request
from pathlib import Path
from typing import List, Literal, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger("dutchie.embedder")

DEFAULT_EMBED_MODEL = "Xenova/multilingual-e5-small"
EMBED_DIM = 384
MAX_SEQ_LEN = 512

MODEL_FILE_CANDIDATES = [
    ("onnx/model_int8.onnx", "model_int8.onnx"),
    ("onnx/model_quantized.onnx", "model_quantized.onnx"),
    ("onnx/model.onnx", "model.onnx"),
]


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    try:
        urllib.request.urlretrieve(url, tmp)
        if not tmp.exists() or tmp.stat().st_size < 10_000:
            raise RuntimeError(f"Downloaded file unexpectedly small: {url}")
        tmp.replace(dest)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def ensure_e5_assets(embed_dir: Path, repo: str = DEFAULT_EMBED_MODEL) -> Tuple[Path, Path]:
    safe_dir = embed_dir / repo.replace("/", "--")
    safe_dir.mkdir(parents=True, exist_ok=True)

    tok_path = safe_dir / "tokenizer.json"
    if not tok_path.exists() or tok_path.stat().st_size < 10_000:
        url = f"https://huggingface.co/{repo}/resolve/main/tokenizer.json"
        logger.info("Downloading embedding tokenizer from %s", url)
        _download_file(url, tok_path)

    for _remote, local_name in MODEL_FILE_CANDIDATES:
        candidate = safe_dir / local_name
        if candidate.exists() and candidate.stat().st_size > 1_000_000:
            return candidate, tok_path

    last_err: Exception | None = None
    for remote, local_name in MODEL_FILE_CANDIDATES:
        url = f"https://huggingface.co/{repo}/resolve/main/{remote}"
        dest = safe_dir / local_name
        try:
            logger.info("Downloading ungated embedding ONNX from %s", url)
            _download_file(url, dest)
            return dest, tok_path
        except Exception as exc:
            last_err = exc
            logger.warning("Failed downloading %s: %s", url, exc)
    raise RuntimeError(f"Could not download embedding model {repo}: {last_err}")


def _mean_pool_l2(hidden: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    mask = attention_mask.astype(np.float32)[:, :, np.newaxis]
    summed = (hidden * mask).sum(axis=1)
    counts = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
    pooled = summed / counts
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    norms = np.clip(norms, a_min=1e-12, a_max=None)
    return (pooled / norms).astype(np.float32)


class MultilingualTextEmbedder:
    """Thread-safe lazy CPU ONNX embedder for multilingual-e5-small (384-dim, 0 MiB VRAM)."""

    def __init__(
        self,
        embed_dir: Path,
        repo: str = DEFAULT_EMBED_MODEL,
        intra_threads: int = 3,
        idle_unload_s: int = 300,
    ):
        self.embed_dir = embed_dir
        self.repo = repo
        self.intra_threads = max(1, int(intra_threads))
        self.idle_unload_s = max(0, int(idle_unload_s))
        self._lock = threading.Lock()
        self._session = None
        self._tokenizer = None
        self._input_names: set[str] = set()
        self._last_used: float = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    @property
    def last_used(self) -> float:
        return self._last_used

    def _ensure_loaded_locked(self) -> None:
        if self._session is not None and self._tokenizer is not None:
            return
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_path, tok_path = ensure_e5_assets(self.embed_dir, self.repo)
        tokenizer = Tokenizer.from_file(str(tok_path))
        tokenizer.enable_truncation(max_length=MAX_SEQ_LEN)
        tokenizer.enable_padding(pad_id=1, pad_token="<pad>")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.intra_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3

        session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {inp.name for inp in session.get_inputs()}
        self._tokenizer = tokenizer
        self._session = session
        self._last_used = time.monotonic()
        logger.info(
            "Loaded multilingual embedder (%s, file=%s, inputs=%s, 0 MiB VRAM)",
            self.repo,
            model_path.name,
            sorted(self._input_names),
        )

    def unload(self) -> bool:
        with self._lock:
            if self._session is None:
                return False
            self._session = None
            self._tokenizer = None
            self._input_names.clear()
            logger.info("Unloaded idle text embedder (%s)", self.repo)
            return True

    def embed(
        self,
        texts: Sequence[str],
        input_type: Literal["none", "query", "passage"] = "none",
        batch_size: int = 32,
    ) -> Tuple[str, int, List[List[float]]]:
        if not texts:
            return self.repo, EMBED_DIM, []

        prefix = ""
        if input_type == "query":
            prefix = "query: "
        elif input_type == "passage":
            prefix = "passage: "

        prepared: List[str] = []
        for raw in texts:
            t = str(raw or "").strip()
            if not t:
                prepared.append(prefix + " ")
            elif prefix and not t.lower().startswith(("query:", "passage:")):
                prepared.append(prefix + t)
            else:
                prepared.append(t)

        with self._lock:
            self._ensure_loaded_locked()
            assert self._session is not None and self._tokenizer is not None
            self._last_used = time.monotonic()
            out_vecs: List[List[float]] = []

            for i in range(0, len(prepared), max(1, batch_size)):
                chunk = prepared[i : i + max(1, batch_size)]
                encs = self._tokenizer.encode_batch(chunk)
                input_ids = np.array([e.ids for e in encs], dtype=np.int64)
                attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
                feed = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                }
                if "token_type_ids" in self._input_names:
                    feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

                outputs = self._session.run(None, feed)
                # Prefer token_embeddings (3D) for mask-aware mean pooling, else sentence_embedding (2D).
                arr = np.asarray(outputs[0], dtype=np.float32)
                if arr.ndim == 3:
                    vecs = _mean_pool_l2(arr, attention_mask)
                else:
                    norms = np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12, None)
                    vecs = (arr / norms).astype(np.float32)
                out_vecs.extend(vecs.tolist())

            self._last_used = time.monotonic()
            dim = len(out_vecs[0]) if out_vecs else EMBED_DIM
            return self.repo, dim, out_vecs
