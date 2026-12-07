FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ARG VCS_REF
LABEL org.opencontainers.image.revision="$VCS_REF"

WORKDIR /app
ENV TMPDIR=/tmp
COPY jira_agent/ ./jira_agent/
COPY hermes_plugin/ ./hermes_plugin/
COPY scripts/docker_stand.py ./scripts/docker_stand.py

USER 10001:10001
ENTRYPOINT ["python", "-B", "-m", "jira_agent"]
