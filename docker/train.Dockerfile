# check=skip=InvalidDefaultArgInFrom
# RL post-training image: the sim image plus RLinf and Isaac-GR00T N1.7, for training only.
# The eval sim (astra/sim) stays unchanged. Build context is docker/; versions come from
# docker/versions.env through scripts/build_train.sh.
ARG SIM_IMAGE
FROM ${SIM_IMAGE}

ARG RLINF_COMMIT
ARG RL_GR00T_COMMIT

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Isaac Lab PR #8258 (GR00T N1.7 through RLinf's native loader), backported to the 28a37ce
# checkout the task repo requires. Only extension.py; the PR's test changes build on later
# refactors and are not applied.
COPY patches/isaaclab-28a37ce-rlinf-gr00t-n17.patch /tmp/rlinf-n17.patch
RUN git -C /workspace/isaaclab apply /tmp/rlinf-n17.patch && rm /tmp/rlinf-n17.patch

# Dependencies under the task repo's pins, then RLinf and Isaac-GR00T without their own pins
# (both pin torch and numpy versions the sim cannot use). pip can break Kit's links, so fail if it did.
COPY train-requirements.txt /tmp/train-requirements.txt
RUN "$PYTHON_BIN" -m pip install --no-cache-dir \
        -c /workspace/task/requirements/runtime-constraints.txt -r /tmp/train-requirements.txt \
    && "$PYTHON_BIN" -m pip install --no-cache-dir --no-deps \
        "https://github.com/RLinf/RLinf/archive/${RLINF_COMMIT}.tar.gz" \
        "https://github.com/NVIDIA/Isaac-GR00T/archive/${RL_GR00T_COMMIT}.tar.gz" \
    && rm /tmp/train-requirements.txt \
    && ! find /isaac-sim -xtype l | grep .

# Import check of the pieces training uses (Isaac Lab itself needs Kit running, so not here).
RUN "$PYTHON_BIN" -c "import torch, numpy, transformers, gr00t, rlinf; \
from rlinf.models.embodiment.gr00t import simulation_io; \
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7; \
assert hasattr(simulation_io, 'ACTION_CONVERSION_N1D7'); \
print('torch', torch.__version__, 'numpy', numpy.__version__, 'transformers', transformers.__version__)"

USER isaaclab
WORKDIR /workspace/task
ENTRYPOINT []
CMD ["bash"]
