# EvoLoop grader sandbox image (architecture.md section 4.8 and 6): the agent image plus the security scanner.
# Grading runs in a fresh container from this image with the same hardening as agent runs (--network none,
# read-only rootfs, no capabilities, non-root). Its image ID is recorded with every task evaluation.
FROM evoloop/agent-sandbox:1

USER root
# Pinned: part of the experimental conditions.
RUN pip install "bandit==1.8.3"
USER 10001:10001
LABEL org.evoloop.image="grader-sandbox" org.evoloop.schema="sandbox/1"
