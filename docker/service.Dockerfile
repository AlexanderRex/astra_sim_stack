# Submission image of the camera-guided controller (src/service_workbench.py): no GPU, no weights,
# nothing mounted or downloaded at run time. Build with scripts/build_service_policy.sh.
FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Same versions as in astra/policy, where the controller is developed, but torch without CUDA and
# OpenCV without a GUI. mediapy: the task repo's policy/base.py imports it.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 \
    && pip install grpcio==1.85.3 protobuf==7.36.2 numpy==2.3.1 scipy==1.17.0 \
        opencv-python-headless==5.1.0.95 PyYAML==6.0.4 mediapy==1.2.7 \
    && pip check

COPY third_party/task_repo/policy/ /workspace/task/policy/
COPY third_party/task_repo/robofinals/__init__.py /workspace/task/robofinals/
COPY third_party/task_repo/robofinals/distributed/ /workspace/task/robofinals/distributed/
COPY src/ /workspace/src/

ENV PYTHONPATH=/workspace/src:/workspace/task
WORKDIR /workspace/task
# The evaluator starts the image without arguments and sets ECM27_EVAL_ENDPOINT.
ENTRYPOINT ["python", "-u", "/workspace/src/grpc_runner.py"]
CMD ["/workspace/src/service_workbench.yml"]
