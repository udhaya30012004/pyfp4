FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3-pip \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.11 /usr/bin/python

WORKDIR /workspace

# Install PyTorch (CUDA 12.8) first, then install pyfp4
RUN python -m pip install --upgrade pip && \
    python -m pip install "torch>=2.7.0" --index-url https://download.pytorch.org/whl/cu128

COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/

RUN python -m pip install .

ENTRYPOINT ["pyfp4"]
CMD ["--help"]
