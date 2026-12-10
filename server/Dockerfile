FROM nvidia/cuda:12.9.0-base-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:/root/.local/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast, deterministic Python 3.11 + wheel installs (zero PyTorch needed).
RUN curl -LsSf https://astral.sh/uv/install.sh | sh && \
    uv venv --python 3.11 /opt/venv

WORKDIR /app
COPY requirements.txt .
RUN uv pip install --no-cache -r requirements.txt

# Export pip-installed cuBLAS & cuDNN shared libs so CTranslate2 finds them cleanly.
RUN python -c "\
import pathlib, sysconfig; \
sp = pathlib.Path(sysconfig.get_paths()['purelib']); \
libs = [str(p) for p in sp.glob('nvidia/*/lib') if p.is_dir()]; \
pathlib.Path('/etc/ld.so.conf.d/nvidia-pip.conf').write_text('\n'.join(libs) + '\n')" && \
    ldconfig

COPY app ./app

EXPOSE 18765

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "18765", "--ws-max-size", "16777216"]
