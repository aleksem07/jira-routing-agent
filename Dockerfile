FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS runtime

ARG VCS_REF
LABEL org.opencontainers.image.revision="$VCS_REF"

WORKDIR /app
ENV TMPDIR=/tmp
USER 10001:10001

FROM runtime AS notifications
COPY jira_agent/__init__.py jira_agent/notify.py jira_agent/message_gateway.py jira_agent/jira_read.py jira_agent/journal.py jira_agent/pilot.py jira_agent/model.py jira_agent/router.py ./jira_agent/
ENTRYPOINT ["python", "-B", "-m", "jira_agent.notify"]

FROM runtime AS stand
COPY jira_agent/ ./jira_agent/
COPY hermes_plugin/ ./hermes_plugin/
COPY scripts/docker_stand.py ./scripts/docker_stand.py

ENTRYPOINT ["python", "-B", "-m", "jira_agent"]
