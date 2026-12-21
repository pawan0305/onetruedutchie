# Built directly on the official CUDA llama-server image (Ubuntu 24.04 + CUDA runtime + cuBLAS + llama-server)
# so both llama-server and faster-whisper share identical GLIBC/CUDA libraries with zero mismatch.
FROM ghcr.io/ggml-org/llama.cpp:server-cuda

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:/root/.local/bin:$PATH"

# Move prebuilt llama-server + libggml/libllama binaries into /opt/llama.
RUN mkdir -p /opt/llama && mv /app/* /opt/llama/

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    ffmpeg \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh && \
    uv venv --python 3.11 /opt/venv

WORKDIR /app
COPY requirements.txt .
RUN uv pip install --no-cache -r requirements.txt

# Export pip-installed CUDA / cuBLAS / cuDNN + /opt/llama shared libs cleanly.
RUN python -c "\
import pathlib, sysconfig; \
sp = pathlib.Path(sysconfig.get_paths()['purelib']); \
libs = [str(p) for p in sp.glob('nvidia/*/lib') if p.is_dir()] + ['/opt/llama']; \
pathlib.Path('/etc/ld.so.conf.d/nvidia-pip.conf').write_text('\n'.join(libs) + '\n')" && \
    ldconfig

COPY app ./app

EXPOSE 18765

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:18765/healthz || exit 1

ENTRYPOINT []
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "18765", "--ws-max-size", "16777216"]
