# CPU-only container for evaluating Allie (https://github.com/y0mingzhang/allie)
# on our held-out broadcast positions.
#
# We swap Allie's CUDA PyTorch index for the CPU wheel index so the image stays
# small; inference for this experiment is CPU-only anyway (the Rust engine).

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates curl git \
    && rm -rf /var/lib/apt/lists/*

# allie-fast (the fast CPU engine) is a Rust/PyO3 extension.
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH="/root/.cargo/bin:${PATH}"

ARG ALLIE_COMMIT=6baa4524ce2b80e21e29913fd8f81fd19adbd559
RUN git clone https://github.com/y0mingzhang/allie.git /opt/allie \
    && git -C /opt/allie checkout "${ALLIE_COMMIT}"
WORKDIR /opt/allie

# Use CPU-only PyTorch wheels instead of the multi-GB CUDA wheels.
RUN sed -i 's#https://download.pytorch.org/whl/cu128#https://download.pytorch.org/whl/cpu#g' pyproject.toml \
    && rm -f uv.lock \
    && uv sync --extra bot --extra fast --no-dev

ENV PATH="/opt/allie/.venv/bin:${PATH}"
WORKDIR /work

CMD ["sleep", "infinity"]
