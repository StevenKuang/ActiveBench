# TRACE: unmodified upstream source with the ActiveBench adapter (registry entry `trace`,
# environment `trace`).
# Separate env prefix; the simulator stays in the gs layer.
# Build from the repository root; see README.md for parent-image pins and gates.
ARG BASE_IMAGE=localhost/activebench-gs:latest
ARG ACTIVEGS_IMAGE=localhost/activebench-activegs:latest
ARG MICROMAMBA_URL=https://micro.mamba.pm/api/micromamba/linux-64/2.3.3

FROM ${ACTIVEGS_IMAGE} AS activegs
FROM ${BASE_IMAGE} AS build
ARG MICROMAMBA_URL
ARG TRACE_URL=https://github.com/spikelab-jhu/trace-active-reconstruction.git
ARG TRACE_COMMIT=17364d424437958f6b7cc2247bf51262d1a77a27
RUN apt-get update && apt-get install -y --no-install-recommends \
      git curl bzip2 ca-certificates \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL "${MICROMAMBA_URL}" | tar -xj -C /usr/local bin/micromamba
COPY docker/methods/activegs/locks /deps/activegs
COPY docker/methods/trace/requirements-delta.txt /deps/trace/requirements-delta.txt
RUN cd /deps/activegs && sha256sum -c SHA256SUMS \
 && micromamba create -y -p /opt/conda/envs/trace --file activegs-conda-explicit.txt \
 && micromamba clean -afy
RUN /opt/conda/envs/trace/bin/python -m pip install --no-cache-dir --no-deps \
      --no-build-isolation --require-hashes --index-url https://pypi.org/simple \
      -r /deps/activegs/activegs-pip.hashes.txt \
 && /opt/conda/envs/trace/bin/python -m pip install --no-cache-dir --no-deps \
      --index-url https://pypi.org/simple -r /deps/trace/requirements-delta.txt
# The ActiveGS parent already rebuilt this wheel for H200 and RTX 5090. Reuse its
# bytes and receipts; do not claim the reference machine's binary was rebuilt here.
COPY --from=activegs /opt/wheels/activegs /deps/activegs-wheels
RUN cd /deps/activegs-wheels \
 && sed 's@/wheels/@./@g' SHA256SUMS | sha256sum -c - \
 && grep -q sm_90 cuda-archs.txt && grep -q sm_120 cuda-archs.txt \
 && /opt/conda/envs/trace/bin/python -m pip install --no-cache-dir --no-deps \
      /deps/activegs-wheels/diff_gaussian_rasterization_2d-*.whl \
 && mkdir -p /opt/wheels/trace \
 && cp -a /deps/activegs-wheels /opt/wheels/trace/rasterizer-parent \
 && cp /deps/trace/requirements-delta.txt /opt/wheels/trace/
RUN git clone "${TRACE_URL}" /opt/methods/trace-active-reconstruction \
 && git -C /opt/methods/trace-active-reconstruction checkout --detach "${TRACE_COMMIT}" \
 && test "$(git -C /opt/methods/trace-active-reconstruction rev-parse HEAD)" = "${TRACE_COMMIT}" \
 && test -z "$(git -C /opt/methods/trace-active-reconstruction status --porcelain)" \
 && test -f /opt/methods/trace-active-reconstruction/config/planner/trace_default.yaml \
 && printf '%s\n' "${TRACE_URL}@${TRACE_COMMIT}" > /opt/wheels/trace/SOURCES.txt \
 && /opt/conda/envs/trace/bin/python -m pip freeze --all > /opt/wheels/trace/pip-freeze-image.txt

FROM ${BASE_IMAGE} AS method
RUN apt-get update && apt-get install -y --no-install-recommends \
      git libgomp1 libgl1 libglx0 libopengl0 libglvnd0 libegl1 libx11-6 libxcb1 libxau6 \
      libxdmcp6 libudev1 libbsd0 libmd0 libcap2 zlib1g libstdc++6 libgcc-s1 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/conda/envs/trace /opt/conda/envs/trace
COPY --from=build /opt/methods/trace-active-reconstruction /opt/methods/trace-active-reconstruction
COPY --from=build /opt/wheels/trace /opt/wheels/trace
COPY src/activebench /opt/activebench/src/activebench
COPY docker/methods/trace /opt/activebench/docker/methods/trace
RUN git config --system --add safe.directory /opt/methods/trace-active-reconstruction \
 && chmod 0755 /opt/activebench/docker/methods/trace/smoke.sh
ENV ACTIVEBENCH_ENVS_DIR=/opt/conda/envs \
    TRACE_REPO=/opt/methods/trace-active-reconstruction \
    TORCH_HOME=/data/methods/r3con/torch
# Native mapping imports allocate CUDA/LPIPS at module scope. They belong to the
# explicit GPU smoke, not this CPU build gate.
RUN CUDA_VISIBLE_DEVICES= PYTHONPATH=/opt/activebench/src \
      /opt/conda/envs/trace/bin/python /opt/activebench/docker/methods/trace/smoke.py \
      --cpu-only --output /opt/wheels/trace/cpu-smoke.json
LABEL org.activebench.image="method-trace" \
      org.activebench.trace-source="17364d424437958f6b7cc2247bf51262d1a77a27"
