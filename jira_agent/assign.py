"""Process a Jira queue or close an unknown assignment after manual review."""

import argparse
import json
import os
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from getpass import getpass
from pathlib import Path
from time import monotonic
from uuid import UUID, uuid4

from .jira_read import Budget, ISSUE_KEY, JiraAccessDenied, JiraError, JiraReader, timestamp
from .llm import AssignmentModel, LLMError
from .journal import issue_version as jira_version, prepare_journal
from .pilot import Pilot, Settings, Snapshot
from .router import manual


REVIEW_OUTCOMES = ("assigned", "not_applied", "human_override")


class ResolutionError(ValueError):
    """The operation could not be closed after manual review."""


def resolve_unknown(settings, reader, database, token, op, outcome, reason):
    if settings.mode() != "off":
        raise ResolutionError("Switch the queue to off before resolving an operation")
    reason = reason.strip()
    if str(UUID(op)) != op or outcome not in REVIEW_OUTCOMES or not 1 <= len(reason) <= 500 or not reason.isprintable():
        raise ResolutionError("Supply the original operation UUID and a single-line reason of up to 500 characters")

    budget = Budget(monotonic() + settings.deadline, settings.max_requests)
    reviewer = reader.identity(token, budget, group=settings.operator_group)
    if reviewer == settings.reader_key:
        raise JiraAccessDenied
    scope = settings.base_url + "|" + settings.project
    row = database.execute("SELECT issue,candidate,version FROM operations "
                           "WHERE scope=? AND op=? AND state='pending'", (scope, op)).fetchone()
    if row is None:
        raise ResolutionError("No pending operation in the configured queue")
    key, candidate, version = row
    if not ISSUE_KEY.fullmatch(key) or not key.startswith(settings.project + "-"):
        raise ResolutionError("The operation refers to an issue outside the configured project")

    issue = reader._get("issue/" + key, token, budget, fields="project,issuetype,updated")
    fields = issue["fields"]
    if (issue["key"] != key or fields["project"]["key"] != settings.project
            or fields["issuetype"]["id"] != settings.issue_type):
        raise JiraAccessDenied
    observed_version = jira_version(timestamp(fields["updated"]))
    if settings.mode() != "off":
        raise ResolutionError("The queue mode changed during verification")

    receipt = reader.assignment_operation(token, budget, action="resolve", issue=key, operation=op,
                                           candidate=candidate, version=version, observed_version=observed_version,
                                           outcome=outcome, reason=reason)
    if receipt != {"status": outcome}:
        raise ResolutionError("Jira did not confirm the reviewed outcome")
    resolved_at = datetime.now(timezone.utc).isoformat()
    with database:
        changed = database.execute("UPDATE operations SET state=? WHERE scope=? AND issue=? AND op=? "
                                   "AND state='pending'", (outcome, scope, key, op)).rowcount
        if changed != 1:
            raise ResolutionError("The local operation changed during review")
        prepare_journal(database)
        database.execute("INSERT INTO manual_resolutions VALUES(?,?,?,?,?,?,?)",
                         (scope, op, key, reviewer, outcome, reason, resolved_at))
    return {"status": outcome, "issue": key, "operation": op, "reviewed": True}


class AssignmentWorker:
    def __init__(self, pilot, model, actor_token, database):
        self.pilot = pilot
        self.settings = pilot.settings
        self.reader = pilot.reader
        self.model = model
        self.token = actor_token
        self.db = database
        self.scope = self.settings.base_url + "|" + self.settings.project
        with database:
            prepare_journal(database)
            database.execute("""CREATE TABLE IF NOT EXISTS operations (
                scope TEXT, issue TEXT, version TEXT, candidate TEXT, op TEXT, state TEXT,
                PRIMARY KEY(scope, issue, version))""")
            database.execute("""CREATE TABLE IF NOT EXISTS cursors
                (scope TEXT PRIMARY KEY, last_key TEXT NOT NULL)""")

    def budget(self):
        return Budget(monotonic() + self.settings.deadline, self.settings.max_requests)

    def inputs(self, key, budget):
        settings, reader = self.settings, self.reader
        reviewer = reader.identity(self.token, budget, group=settings.operator_group)
        if (reviewer == settings.reader_key
                or reader.identity(settings.reader_token, budget) != settings.reader_key
                or not reader.read_only(settings.project, settings.reader_token, budget)):
            return None, "reader_permissions"
        issue = reader.issue(key, self.token, budget)
        if ((issue.project, issue.issue_type, issue.status_id) !=
                (settings.project, settings.issue_type, settings.open_status) or not issue.unassigned):
            return None, "already_handled"
        if reader.issue(key, settings.reader_token, budget) != issue:
            return None, "issue_changed"
        return issue, None

    def evidence(self, issue, budget):
        key = issue.key
        reader = self.reader
        settings = self.settings
        snap = self.pilot.snapshot
        if not snap.covers(issue.created, self.pilot.clock(), settings.snapshot_age):
            return None, "history_incomplete"
        label = self.pilot.model.classify(issue.text)
        if label is None:
            return None, "unclear_request"
        sources = [source for source in snap.records
                   if source.id != issue.id and source.completion.label == label
                   and source.completion.confirmed < issue.created]
        eligible = self.pilot._eligibility(key, sources, budget)
        workers = sorted(worker for worker, login in eligible.items() if login)
        aliases = {worker: f"C{i}" for i, worker in enumerate(workers, 1)}
        candidates = {alias: [] for alias in aliases.values()}
        evidence = {}
        for index, source in enumerate(sources, 1):
            work = source.completion
            if work.worker not in aliases:
                continue
            digest = self.pilot._source_digest(source, self.token, budget)
            if digest is None:
                return None, "evidence_restricted"
            ref = f"S{index}"
            candidates[aliases[work.worker]].append({
                "id": ref, "label": list(work.label), "completed_at": work.at.isoformat(),
            })
            evidence[ref] = (source, digest)
        if not candidates:
            return None, "no_confirmed_experience"
        return (candidates, {alias: worker for worker, alias in aliases.items()}, evidence), None

    def reconcile(self, key, candidate, op, receipt=None):
        budget = self.budget()
        if receipt is None:
            receipt = self.reader.assignment_operation(self.token, budget, action="status",
                                                       issue=key, operation=op)
        status = receipt.get("status") if isinstance(receipt, dict) else None
        if status == "assigned":
            observed = self.reader._get("issue/" + key, self.token, budget, fields="assignee")
            if observed["key"] != key:
                return {"status": "unknown", "operation": op}
            assignee = observed["fields"]["assignee"] or {}
            if not isinstance(assignee, dict):
                return {"status": "unknown", "operation": op}
            status = "assigned" if assignee.get("key") == candidate else "human_override"
        if status not in {"assigned", "conflict", "denied", "human_override", "not_applied"}:
            return {"status": "unknown", "operation": op}
        with self.db:
            changed = self.db.execute("UPDATE operations SET state=? WHERE scope=? AND issue=? AND op=? "
                                      "AND state='pending'", (status, self.scope, key, op)).rowcount
            if not changed:
                state = self.db.execute("SELECT state FROM operations WHERE scope=? AND issue=? AND op=?",
                                        (self.scope, key, op)).fetchone()
                return {"status": state[0] if state else "unknown", "operation": op}
        return {"status": status, "operation": op, "candidate": candidate}

    def process(self, key):
        if self.settings.mode() != "auto":
            return manual("pilot_disabled")
        state = self.db.execute("SELECT candidate,op FROM operations "
                                "WHERE scope=? AND issue=? AND state='pending'", (self.scope, key)).fetchone()
        if state:
            return self.reconcile(key, *state)
        budget = self.budget()
        issue, reason = self.inputs(key, budget)
        if reason:
            return manual(reason)
        version = jira_version(issue.updated)

        def handoff(reason):
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO manual_reviews VALUES(?,?,?,?)",
                                (self.scope, key, version, reason))
            return manual(reason)

        existing = self.db.execute("SELECT state FROM operations WHERE scope=? AND issue=? AND version=?",
                                   (self.scope, key, version)).fetchone()
        if existing:
            return handoff("previous_operation_" + existing[0])
        try:
            before, reason = self.evidence(issue, budget)
            if reason:
                return handoff(reason)
            candidates, workers, references = before
            if self.settings.mode() != "auto":
                return manual("pilot_disabled")
            choice = self.model.choose(issue.text, candidates)
            if choice is None:
                return handoff("llm_manual")
            budget = self.budget()
            current, reason = self.inputs(key, budget)
            if reason or current != issue:
                return handoff(reason or "issue_changed")
            after, reason = self.evidence(current, budget)
            if reason or before != after:
                return handoff(reason or "issue_changed")
        except LLMError as error:
            return handoff(error.reason)
        except (JiraError, KeyError, TypeError, ValueError):
            return handoff("jira_unavailable")
        if self.settings.mode() != "auto":
            return manual("pilot_disabled")
        worker = workers[choice["candidate"]]
        selected = [references[ref] for ref in choice["sources"]]
        proofs = sorted(":".join((src.key, src.id, jira_version(src.updated), digest))
                        for src, digest in selected)
        op = str(uuid4())
        with self.db:
            inserted = self.db.execute("INSERT OR IGNORE INTO operations VALUES(?,?,?,?,?, 'pending')",
                                       (self.scope, key, version, worker, op)).rowcount
            if not inserted:
                return {"status": "in_progress"}
            self.db.execute("DELETE FROM manual_reviews WHERE scope=? AND issue=? AND version=?",
                            (self.scope, key, version))
            for source, _ in selected:
                self.db.execute("INSERT INTO decision_sources VALUES(?,?,?,?,?,?)",
                                (self.scope, op, source.key, source.id, source.updated.isoformat(),
                                 " / ".join(source.completion.label)))
        if self.settings.mode() != "auto":
            return {"status": "unknown", "operation": op}
        try:
            receipt = self.reader.assignment_operation(self.token, self.budget(), action="assign", issue=key,
                                                       candidate=worker, version=version, operation=op,
                                                       evidence=proofs)
            return self.reconcile(key, worker, op, receipt)
        except (JiraError, KeyError, TypeError, ValueError):
            return {"status": "unknown", "operation": op}

    def once(self):
        if self.settings.mode() != "auto":
            return [{"status": "off"}]
        results = []
        pending = self.db.execute("SELECT issue,candidate,op FROM operations "
                                  "WHERE scope=? AND state='pending'", (self.scope,)).fetchall()
        for key, worker, op in pending:
            try:
                result = self.reconcile(key, worker, op)
            except (JiraError, ValueError, KeyError, TypeError):
                result = {"status": "unknown", "operation": op}
            results.append(dict(result, issue=key))
        cursor = self.db.execute("SELECT last_key FROM cursors WHERE scope=?", (self.scope,)).fetchone()
        last = cursor[0] if cursor else ""
        settings = self.settings
        query = (f'project="{settings.project}" AND issuetype={settings.issue_type} '
                 f'AND status={settings.open_status} AND assignee IS EMPTY')
        if last:
            if not ISSUE_KEY.fullmatch(last):
                raise ValueError("Invalid queue cursor")
            query += f' AND key > "{last}"'
        page = self.reader._get("search", settings.reader_token, self.budget(),
                                jql=query + " ORDER BY key ASC", fields="key", maxResults=25)
        keys = [row["key"] for row in page["issues"]]
        for key in keys:
            if not ISSUE_KEY.fullmatch(key) or not key.startswith(settings.project + "-"):
                raise ValueError("Invalid queue result")
            try:
                result = self.process(key)
            except LLMError as error:
                result = manual(error.reason)
            except (JiraError, ValueError, KeyError, TypeError):
                result = manual("jira_unavailable")
            results.append(dict(result, issue=key))
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO cursors VALUES(?,?)", (self.scope, key))
        if not keys:
            with self.db:
                self.db.execute("DELETE FROM cursors WHERE scope=?", (self.scope,))
        return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--once", action="store_true")
    actions.add_argument("--resolve-operation", metavar="UUID")
    parser.add_argument("--outcome", choices=REVIEW_OUTCOMES, help="result verified in the Jira change log")
    parser.add_argument("--reason", help="reason for manually closing the original operation")
    parser.add_argument("--env-file", help="LLM connection settings")
    args = parser.parse_args(argv)
    if args.resolve_operation and (args.outcome is None or args.reason is None or args.env_file):
        parser.error("--resolve-operation requires --outcome and --reason and uses no LLM settings")
    if args.once and (args.outcome is not None or args.reason is not None):
        parser.error("--outcome and --reason require --resolve-operation")
    try:
        settings = Settings.from_environment(os.environ)
        if args.once and settings.mode() != "auto":
            print('{"status":"off"}')
            return 0
        state_path = Path(os.environ["JIRA_ASSIGN_STATE_DB"])
        if not state_path.is_absolute():
            raise ValueError("An absolute persistent state path is required")
        reader = JiraReader(settings.base_url, settings.completion_field)
        if args.resolve_operation:
            if not sys.stdin.isatty():
                raise ResolutionError("Run manual resolution from a terminal to enter the operator Jira PAT")
            with closing(sqlite3.connect(state_path.as_uri() + "?mode=rw", uri=True)) as database:
                result = resolve_unknown(settings, reader, database, getpass("Operator Jira PAT: "),
                                         args.resolve_operation, args.outcome, args.reason)
            print(json.dumps(result, ensure_ascii=False))
            return 0
        pilot = Pilot(settings, Snapshot.load(settings), reader)
        model = AssignmentModel.from_environment(args.env_file)
        with closing(sqlite3.connect(state_path)) as database:
            worker = AssignmentWorker(pilot, model, os.environ["JIRA_ASSIGN_AGENT_TOKEN"], database)
            print(json.dumps(worker.once(), ensure_ascii=False))
    except ResolutionError as error:
        print(str(error), file=sys.stderr)
        return 1
    except (OSError, sqlite3.Error, JiraError, KeyError, ValueError, TypeError):
        print("Assignment run failed: check configuration, storage and Jira connectivity", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
