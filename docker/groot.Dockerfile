# Policy image with GR00T in the policy process: Isaac-GR00T's locked environment (numpy 1.26,
# torch 2.9 cu128, which bring their own CUDA libraries) plus the gRPC client. No CUDA base image.
# Self-contained: the checkpoint and Cosmos-Reason2-2B are inside, nothing is downloaded at run time.
# Build with scripts/build_groot_policy.sh (build context: repo root; named context "weights":
# src/astra/checkpoints; Isaac-GR00T checked out in third_party/isaac_gr00t at ISAAC_GR00T_COMMIT).
FROM python:3.12-slim-bookworm
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_PROJECT_ENVIRONMENT=/opt/gr00t-venv \
    UV_PYTHON=/usr/local/bin/python3.12 \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy

RUN pip install uv==0.8.14

# Isaac-GR00T's own lockfile, without its dev extra and without TensorRT (6 GB; only Isaac-GR00T's
# scripts/deployment use it, inference goes through PyTorch). The wheels/ dir is a path source in
# pyproject.toml.
WORKDIR /opt/isaac_gr00t
COPY third_party/isaac_gr00t/pyproject.toml third_party/isaac_gr00t/uv.lock ./
COPY third_party/isaac_gr00t/scripts/deployment/dgpu/wheels/ ./scripts/deployment/dgpu/wheels/
# grpcio for the evaluation client; the task repo's stubs work with GR00T's protobuf 6.
RUN uv sync --frozen --no-install-project --no-cache \
        --no-install-package tensorrt-cu12 \
        --no-install-package tensorrt-cu12-bindings \
        --no-install-package tensorrt-cu12-libs \
    && uv pip install --python /opt/gr00t-venv/bin/python --no-cache grpcio==1.85.3 mediapy==1.2.7 \
    && uv pip check --python /opt/gr00t-venv/bin/python

# Weights before code, so a code change does not copy them again.
ARG GROOT_CHECKPOINT=checkpoint-30000
# "weights" is a named build context (--build-context), not a stage, hence the DL3022 ignores.
# The whole hub cache: newer huggingface_hub keeps large files in hub/blobs/, outside the model's folder.
# hadolint ignore=DL3022
COPY --from=weights hf_home/hub/ /opt/hf/
# hadolint ignore=DL3022
COPY --from=weights ${GROOT_CHECKPOINT}/ /opt/groot/checkpoint/

COPY third_party/isaac_gr00t/gr00t/ ./gr00t/
COPY third_party/task_repo/policy/ /workspace/task/policy/
COPY third_party/task_repo/robofinals/__init__.py /workspace/task/robofinals/
COPY third_party/task_repo/robofinals/distributed/ /workspace/task/robofinals/distributed/
COPY src/ /workspace/src/

# Offline: Cosmos-Reason2-2B is read from HF_HUB_CACHE. GROOT_PATCH_MISTRAL: transformers asks the Hub
# about Mistral tokenizers even offline. NO_ALBUMENTATIONS_UPDATE: no version check at import.
ENV PATH=/opt/gr00t-venv/bin:${PATH} \
    VIRTUAL_ENV=/opt/gr00t-venv \
    PYTHONPATH=/workspace/src:/workspace/task:/opt/isaac_gr00t \
    HF_HUB_CACHE=/opt/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    GROOT_PATCH_MISTRAL=1 \
    NO_ALBUMENTATIONS_UPDATE=1
WORKDIR /workspace/task
# The evaluator starts the image without arguments and sets ECM27_EVAL_ENDPOINT.
ENTRYPOINT ["python", "-u", "/workspace/src/grpc_runner.py"]
CMD ["/workspace/src/astra/config/groot_submission.yml"]
