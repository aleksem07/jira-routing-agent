"""Read-only recommendations for one Jira Data Center queue."""

import argparse
import hashlib
import json
import logging
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import BoundedSemaphore
from time import monotonic
from uuid import uuid4

from .jira_read import (
    ISSUE_KEY, TOKEN, Budget, DeadlineExceeded, JiraAccessDenied, JiraReader,
    JiraUnavailable, parse_json, timestamp,
)
from .model import MODEL_VERSION, SUPPORTED_LABELS, LocalModel
from .router import manual, rank_votes


POLICY_VERSION = "jira-pilot-v2"
MAX_SNAPSHOT_BYTES = 2 * 1024 * 1024
MAX_RECORDS = 2_000
AUDIT = logging.getLogger("jira_agent.pilot.audit")


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9._@-]{1,128}", value):
        raise ValueError("Invalid identifier")
    return value


def label_pair(value):
    if (not isinstance(value, list) or not all(isinstance(item, str) for item in value)
            or tuple(value) not in SUPPORTED_LABELS):
        raise ValueError("Unsupported label")
    return tuple(value)


@dataclass(frozen=True)
class Completion:
    worker: str
    at: datetime
    confirmed: datetime
    label: tuple

    @classmethod
    def parse(cls, record):
        if not isinstance(record, dict) or set(record) != {"worker", "completed_at", "confirmed_at", "label"}:
            raise ValueError("Invalid completion record")
        at, confirmed = timestamp(record["completed_at"]), timestamp(record["confirmed_at"])
        if confirmed < at:
            raise ValueError("Completion confirmed before work")
        return cls(_identifier(record["worker"]), at, confirmed, label_pair(record["label"]))


@dataclass(frozen=True)
class Source:
    key: str
    id: str
    updated: datetime
    completion: Completion

    @classmethod
    def parse(cls, record, project):
        if not isinstance(record, dict) or set(record) != {"key", "id", "updated", "completion"}:
            raise ValueError("Invalid history record")
        key = _identifier(record["key"])
        if not ISSUE_KEY.fullmatch(key) or not key.startswith(project + "-"):
            raise ValueError("History outside the configured project")
        return cls(key, _identifier(record["id"]), timestamp(record["updated"]),
                   Completion.parse(record["completion"]))


@dataclass(frozen=True)
class Snapshot:
    version: str
    starts: datetime
    through: datetime
    published: datetime
    records: tuple

    def covers(self, created, now, max_age):
        return (self.starts < created <= self.through
                and self.published <= now <= self.through + timedelta(seconds=max_age))

    @classmethod
    def load(cls, settings):
        path, digest = settings.snapshot_file, settings.snapshot_digest
        with Path(path).open("rb") as stream:
            raw = stream.read(MAX_SNAPSHOT_BYTES + 1)
        if len(raw) > MAX_SNAPSHOT_BYTES or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Snapshot digest or size mismatch")
        data = parse_json(raw)
        expected = {"schema", "jira", "project", "issue_type", "completed_status", "completion_field", "complete",
                    "from", "through", "published_at", "record_count", "records"}
        if (not isinstance(data, dict) or set(data) != expected or type(data["schema"]) is not int
                or data["schema"] != 1 or data["complete"] is not True
                or (data["jira"], data["project"], data["issue_type"], data["completed_status"],
                    data["completion_field"]) != (settings.base_url.rstrip("/"), settings.project,
                    settings.issue_type, settings.completed_status, settings.completion_field)):
            raise ValueError("Snapshot is incomplete or outside the configured queue")
        starts = timestamp(data["from"])
        through = timestamp(data["through"])
        published = timestamp(data["published_at"])
        rows = data["records"]
        if (not starts < through <= published or not isinstance(rows, list) or len(rows) > MAX_RECORDS
                or type(data["record_count"]) is not int or data["record_count"] != len(rows)):
            raise ValueError("Invalid snapshot interval or record count")
        records = tuple(Source.parse(row, settings.project) for row in rows)
        if (len({item.id for item in records}) != len(records)
                or len({item.key for item in records}) != len(records)
                or any(not (starts <= item.completion.at <= item.completion.confirmed < through
                            and item.completion.confirmed <= item.updated <= published) for item in records)):
            raise ValueError("Repeated or out-of-interval history record")
        return cls(digest, starts, through, published, records)


@dataclass(frozen=True)
class Settings:
    base_url: str
    project: str
    issue_type: str
    open_status: str
    completed_status: str
    completion_field: str
    reader_key: str
    reader_token: str = field(repr=False)
    candidate_group: str
    reviewer_group: str
    operator_group: str
    mode_file: Path
    snapshot_file: Path
    snapshot_digest: str
    snapshot_age: int = 86_400
    deadline: int = 10
    max_requests: int = 64
    max_inflight: int = 4
    max_auth_inflight: int = 4

    @classmethod
    def from_environment(cls, environment):
        names = ("base_url", "project", "issue_type", "open_status", "completed_status", "completion_field",
                 "reader_key", "reader_token", "candidate_group", "reviewer_group", "operator_group",
                 "mode_file", "snapshot_file")
        values = {name: environment.get("JIRA_PILOT_" + name.upper(), "") for name in names}
        digest = environment.get("JIRA_PILOT_SNAPSHOT_SHA256", "")
        if not all(values.values()) or not digest:
            raise ValueError("JIRA_PILOT settings are incomplete")
        if (not ISSUE_KEY.fullmatch(values["project"] + "-1")
                or values["open_status"] == values["completed_status"]
                or not all(re.fullmatch(r"[0-9]+", values[name])
                           for name in ("issue_type", "open_status", "completed_status"))
                or not TOKEN.fullmatch(values["reader_token"]) or values["reviewer_group"] == values["operator_group"]
                or not re.fullmatch(r"[a-f0-9]{64}", digest)):
            raise ValueError("Invalid JIRA_PILOT settings")
        _identifier(values["reader_key"])
        limits = {}
        for field_name, env_name, default, minimum, maximum in (
            ("snapshot_age", "SNAPSHOT_MAX_AGE", 86_400, 60, 604_800),
            ("deadline", "DEADLINE", 10, 1, 30), ("max_requests", "MAX_REQUESTS", 64, 1, 128),
            ("max_inflight", "MAX_INFLIGHT", 4, 1, 16),
            ("max_auth_inflight", "MAX_AUTH_INFLIGHT", 4, 1, 16),
        ):
            value = int(environment.get("JIRA_PILOT_" + env_name, default))
            if not minimum <= value <= maximum:
                raise ValueError("Invalid JIRA_PILOT limit")
            limits[field_name] = value
        values.update(mode_file=Path(values["mode_file"]), snapshot_file=Path(values["snapshot_file"]))
        return cls(snapshot_digest=digest, **values, **limits)

    def mode(self):
        try:
            with self.mode_file.open("rb") as stream:
                value = stream.read(17)
                if len(value) > 16:
                    return "off"
                return {b"shadow": "shadow", b"operator": "operator", b"auto": "auto"}.get(value.strip(), "off")
        except OSError:
            return "off"


class Pilot:
    def __init__(self, settings, snapshot, reader, *, clock=None):
        self.settings = settings
        self.snapshot = snapshot
        self.reader = reader
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.model = LocalModel()

    def authorize_viewer(self, token, mode, budget):
        group = self.settings.reviewer_group if mode == "shadow" else self.settings.operator_group
        viewer = self.reader.identity(token, budget, group=group)
        if viewer == self.settings.reader_key:
            raise JiraAccessDenied
        return viewer, group

    def decide(self, key, viewer_token, viewer, group, budget):
        with self.reader.recommendation_connections():
            try:
                operator_issue = self.reader.issue(key, viewer_token, budget)
            except JiraAccessDenied:
                return "404 Not Found", manual("issue_unavailable")
            try:
                result = self._recommend(operator_issue, viewer, viewer_token, group, budget)
            except (JiraAccessDenied, JiraUnavailable):
                result = manual("jira_unavailable")
            return "200 OK", result

    def _recommend(self, issue, viewer, viewer_token, group, budget):
        settings, snapshot = self.settings, self.snapshot
        token = settings.reader_token
        if (issue.project, issue.issue_type) != (settings.project, settings.issue_type):
            return manual("outside_queue")
        if not issue.unassigned or issue.status_id != settings.open_status:
            return manual("already_handled")
        if (self.reader.identity(token, budget) != settings.reader_key
                or not self.reader.read_only(settings.project, token, budget)):
            return manual("reader_permissions")
        if self.reader.issue(issue.key, token, budget) != issue:
            return manual("issue_changed")
        if not snapshot.covers(issue.created, self.clock(), settings.snapshot_age):
            return manual("history_incomplete")
        label = self.model.classify(issue.text)
        if label is None:
            return manual("unclear_request")

        sources = [source for source in snapshot.records
                   if source.id != issue.id and source.completion.label == label
                   and source.completion.confirmed < issue.created]
        eligibility = self._eligibility(issue.key, sources, budget)
        voting_sources = [source for source in sources if eligibility[source.completion.worker]]
        votes = defaultdict(list)
        for source in voting_sources:
            votes[source.completion.worker].append(
                (source.key, settings.completion_field, source.completion.at))
        decision = rank_votes(votes)
        if decision["status"] == "prepared" and self._eligibility(issue.key, sources, budget) != eligibility:
            return manual("eligibility_changed")
        try:
            if not all(self._source_digest(source, viewer_token, budget) for source in voting_sources):
                return manual("evidence_restricted")
        except (JiraAccessDenied, JiraUnavailable, ValueError, RecursionError):
            return manual("evidence_restricted")
        if decision["status"] == "manual":
            return decision
        if (self.reader.identity(viewer_token, budget, group=group) != viewer
                or self.reader.issue(issue.key, viewer_token, budget) != issue
                or self.reader.issue(issue.key, token, budget) != issue):
            return manual("issue_changed")
        budget.check()
        return dict(decision, status="recommended", label=list(label), issue=issue.key,
                    candidate_login=eligibility[decision["candidate"]],
                    issue_version=issue.updated.isoformat(), snapshot_version=snapshot.version,
                    history_from=snapshot.starts.isoformat(), history_through=snapshot.through.isoformat(),
                    links={card: f"{settings.base_url.rstrip('/')}/browse/{card}"
                           for card, _, _ in decision["sources"]})

    def _eligibility(self, issue_key, sources, budget):
        settings = self.settings
        return {worker: self.reader.eligible(issue_key, worker, settings.candidate_group,
                                             settings.reader_token, budget)
                for worker in sorted({source.completion.worker for source in sources})}

    def _source_digest(self, source, viewer_token, budget):
        settings = self.settings
        # A field on the completed issue is the source. Its live value and version
        # must still match for both Jira identities.
        for token in (settings.reader_token, viewer_token):
            issue = self.reader.issue(source.key, token, budget, history=True)
            if (issue.id != source.id or issue.updated != source.updated or issue.status_id != settings.completed_status
                    or (issue.project, issue.issue_type) != (settings.project, settings.issue_type)
                    or issue.completion is None or len(issue.completion) > 1024
                    or Completion.parse(parse_json(issue.completion)) != source.completion):
                return None
        return hashlib.sha256(issue.completion.encode()).hexdigest()


class _PoolUnavailable(Exception):
    pass


class _RequestPool:
    def __init__(self, limit, name, busy_reason):
        self.busy_reason = busy_reason
        self.slots = BoundedSemaphore(limit)
        self.workers = ThreadPoolExecutor(max_workers=limit, thread_name_prefix=name)

    def run(self, budget, call, *args):
        budget.check()
        if not self.slots.acquire(blocking=False):
            raise _PoolUnavailable(self.busy_reason)

        def work():
            try:
                return call(*args, budget)
            finally:
                # The slot belongs to the worker, even after the caller times out.
                self.slots.release()

        try:
            future = self.workers.submit(work)
        except RuntimeError:
            self.slots.release()
            raise _PoolUnavailable("pilot_disabled") from None
        return future.result(timeout=budget.check())

    def close(self):
        self.workers.shutdown(wait=False)


class Application:
    def __init__(self, pilot):
        self.pilot = pilot
        settings = pilot.settings
        self.authorization = _RequestPool(settings.max_auth_inflight, "jira-auth", "pilot_auth_busy")
        self.recommendations = _RequestPool(settings.max_inflight, "jira-read", "pilot_busy")

    def close(self):
        self.authorization.close()
        self.recommendations.close()

    def __call__(self, environ, start_response):
        started = monotonic()
        trace = uuid4().hex
        settings = self.pilot.settings
        mode = settings.mode()
        status, result = self._route(environ, mode, started + settings.deadline)
        if result["status"] == "recommended" and settings.mode() != mode:
            status, result = "503 Service Unavailable", manual("pilot_disabled")
        AUDIT.info(json.dumps({
            "trace_id": trace, "policy": POLICY_VERSION, "model": MODEL_VERSION,
            "snapshot": self.pilot.snapshot.version, "mode": mode, "reason": result["reason"],
            "duration_ms": round((monotonic() - started) * 1_000),
        }))
        result.update(trace_id=trace, mode=mode)
        raw = json.dumps(result, ensure_ascii=False).encode()
        headers = [("Content-Type", "application/json; charset=utf-8"), ("Cache-Control", "no-store"),
                   ("Content-Length", str(len(raw))), ("X-Content-Type-Options", "nosniff")]
        if status.startswith("401"):
            headers.append(("WWW-Authenticate", "Bearer"))
        if status.startswith("405"):
            headers.append(("Allow", "GET"))
        start_response(status, headers)
        return [raw]

    def _route(self, environ, mode, deadline):
        path = environ.get("PATH_INFO", "")
        prefix = "/v1/recommendations/"
        key = path[len(prefix):]
        settings = self.pilot.settings
        if (not path.startswith(prefix) or not ISSUE_KEY.fullmatch(key)
                or not key.startswith(settings.project + "-") or environ.get("QUERY_STRING")):
            return "404 Not Found", manual("issue_unavailable")
        if environ.get("REQUEST_METHOD") != "GET":
            return "405 Method Not Allowed", manual("method_not_allowed")
        if mode == "off":
            return "503 Service Unavailable", manual("pilot_disabled")
        scheme, _, token = environ.get("HTTP_AUTHORIZATION", "").partition(" ")
        if scheme.lower() != "bearer" or not TOKEN.fullmatch(token):
            return "401 Unauthorized", manual("viewer_unauthorized")
        budget = Budget(deadline, settings.max_requests)
        try:
            viewer, group = self.authorization.run(budget, self.pilot.authorize_viewer, token, mode)
            if settings.mode() != mode:
                return "503 Service Unavailable", manual("pilot_disabled")
            return self.recommendations.run(budget, self.pilot.decide, key, token, viewer, group)
        except JiraAccessDenied:
            return "401 Unauthorized", manual("viewer_unauthorized")
        except _PoolUnavailable as error:
            return "503 Service Unavailable", manual(str(error))
        except (TimeoutError, DeadlineExceeded):
            return "503 Service Unavailable", manual("jira_budget_exhausted")
        except JiraUnavailable:
            return "503 Service Unavailable", manual("jira_unavailable")


def create_app(environment=None):
    settings = Settings.from_environment(os.environ if environment is None else environment)
    reader = JiraReader(settings.base_url, settings.completion_field)
    snapshot = Snapshot.load(settings)
    return Application(Pilot(settings, snapshot, reader))


def main(argv=None):
    from wsgiref.simple_server import WSGIRequestHandler, make_server

    class QuietHandler(WSGIRequestHandler):
        def log_message(self, format, *args):
            pass

    parser = argparse.ArgumentParser(description="Local Jira read-only pilot endpoint")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--check-config", action="store_true", help="validate configuration without network calls")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("Invalid port")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        app = create_app()
    except (OSError, ValueError, RecursionError):
        parser.exit(2, "Invalid Jira pilot configuration or snapshot\n")
    try:
        if args.check_config:
            print(f"Snapshot verified: {app.pilot.snapshot.version}")
        else:
            with make_server("127.0.0.1", args.port, app, handler_class=QuietHandler) as server:
                server.serve_forever()
    except KeyboardInterrupt:
        return 0
    finally:
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
