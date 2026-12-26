# EvoLoop agent sandbox image (architecture.md section 6).
# Built once with network access; containers created from it run with --network none, read-only rootfs,
# no capabilities and a non-root user. The image ID (sha256) is recorded in every run's environment manifest.
FROM python:3.13-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ripgrep coreutils \
 && rm -rf /var/lib/apt/lists/*

# Pinned tool versions: part of the experimental conditions.
RUN pip install "pytest==8.3.5" "ruff==0.11.13" "mypy==1.16.1"

RUN groupadd --gid 10001 agent \
 && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /tmp --shell /usr/sbin/nologin agent \
 && mkdir -p /workspace && chown agent:agent /workspace

# Git refuses repositories owned by another uid unless marked safe; config lives in /etc (read-only at run time).
RUN git config --system safe.directory /workspace \
 && git config --system user.name "evoloop" \
 && git config --system user.email "evoloop@sandbox.invalid" \
 && git config --system init.defaultBranch main \
 && git config --system advice.detachedHead false

USER 10001:10001
WORKDIR /workspace
LABEL org.evoloop.image="agent-sandbox" org.evoloop.schema="sandbox/1"
CMD ["sleep", "infinity"]
