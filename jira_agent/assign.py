"""Plan and execute assignments through the Hermes MCP connection."""

from math import ceil
from threading import Event
from time import monotonic, time
from uuid import uuid4

from .jira_read import Budget, DeadlineExceeded, DeadlineRunner, ISSUE_KEY, JiraError
from .journal import issue_version as jira_version, prepare_journal
from .llm import BIDI_CONTROLS_OR_TAGS, LLMError, MAX_ASSIGNMENT_MODEL_CALLS, MODEL_WINDOW_SECONDS
from .router import manual


MAX_PENDING_PER_PASS = 25


def assignment_label(text, classify):
    return None if BIDI_CONTROLS_OR_TAGS.search(text) else classify(text)


def model_candidates(works):
    workers = sorted({worker for _, worker, _ in works})
    aliases = {worker: f"C{i}" for i, worker in enumerate(workers, 1)}
    candidates = {alias: [] for alias in aliases.values()}
    for ref, worker, completed_at in works:
        candidates[aliases[worker]].append({"id": ref, "completed_at": completed_at.isoformat()})
    return candidates, {alias: worker for worker, alias in aliases.items()}


class AssignmentSelection:
    def __init__(self, model):
        self.model = model
        self.runner = DeadlineRunner("jira-assignment-model")

    def choose(self, label, candidates, budget):
        return self.runner.run(budget, lambda: self.model.choose(label, candidates, timeout=budget.check()),
                               busy=LLMError("llm_busy"))


class AssignmentWorker:
    def __init__(self, pilot, model, actor_token, database, *, mcp):
        self.pilot = pilot
        self.settings = pilot.settings
        self.reader = pilot.reader
        self.selection = AssignmentSelection(model)
        self.jira_calls = DeadlineRunner("jira-assignment-rest")
        self.token = actor_token
        self.db = database
        self.mcp = mcp
        self.scope = self.settings.base_url + "|" + self.settings.project
        with database:
            prepare_journal(database)
            database.execute("""CREATE TABLE IF NOT EXISTS operations (
                scope TEXT, issue TEXT, version TEXT, candidate TEXT, op TEXT, state TEXT,
                PRIMARY KEY(scope, issue, version))""")
            database.execute("CREATE INDEX IF NOT EXISTS operation_states ON operations(scope,state)")
            database.execute("""CREATE TABLE IF NOT EXISTS cursors
                (scope TEXT PRIMARY KEY, last_key TEXT NOT NULL)""")

    def budget(self):
        return Budget(monotonic() + self.settings.deadline, self.settings.max_requests, self.jira_calls)

    def reserve_model_call(self, budget):
        with self.db:
            # Serialize quota reservations across workers using this journal.
            self.db.execute("BEGIN IMMEDIATE")
            budget.check()
            now = time()
            self.db.execute("DELETE FROM assignment_model_calls WHERE started_at <= ?", (now - MODEL_WINDOW_SECONDS,))
            count, oldest = self.db.execute("SELECT COUNT(*), MIN(started_at) FROM assignment_model_calls").fetchone()
            if count >= MAX_ASSIGNMENT_MODEL_CALLS:
                return ceil(oldest + MODEL_WINDOW_SECONDS - now)
            self.db.execute("INSERT INTO assignment_model_calls VALUES (?)", (now,))
        return None

    def inputs(self, key, budget):
        settings, reader = self.settings, self.reader
        reviewer = reader.identity(self.token, budget, group=settings.operator_group)
        if (reviewer == settings.reader_key
                or reader.identity(settings.reader_token, budget) != settings.reader_key
                or not reader.read_only(settings.project, settings.reader_token, budget)):
            return None, "reader_permissions"
        if reviewer != self.mcp.actor or not reader.can_assign(key, self.token, budget):
            return None, "assign_permission"
        issue = reader.issue(key, self.token, budget)
        if ((issue.project, issue.issue_type, issue.status_id) !=
                (settings.project, settings.issue_type, settings.open_status) or not issue.unassigned):
            return None, "already_handled"
        if reader.issue(key, settings.reader_token, budget) != issue:
            return None, "issue_changed"
        return issue, None

    def evidence(self, issue, budget):
        key = issue.key
        settings = self.settings
        snap = self.pilot.snapshot
        if not snap.covers(issue.created, self.pilot.clock(), settings.snapshot_age):
            return None, "history_incomplete"
        label = assignment_label(issue.text, self.pilot.model.classify)
        if label is None:
            return None, "unclear_request"
        sources = [source for source in snap.records
                   if source.id != issue.id and source.completion.label == label
                   and source.completion.confirmed < issue.created]
        eligible = self.pilot._eligibility(key, sources, budget)
        evidence = {}
        for index, source in enumerate(sources, 1):
            if not eligible[source.completion.worker]:
                continue
            digest = self.pilot._source_digest(source, self.token, budget)
            if digest is None:
                return None, "evidence_restricted"
            evidence[f"S{index}"] = (source, digest)
        if not evidence:
            return None, "no_confirmed_experience"
        candidates, workers = model_candidates([
            (ref, source.completion.worker, source.completion.at) for ref, (source, _) in evidence.items()
        ])
        return (label, candidates, workers, evidence), None

    def confirm_assignment(self, key, candidate, op, budget):
        observed = self.reader._get("issue/" + key, self.token, budget, fields="assignee")
        if observed["key"] != key:
            return {"status": "unknown", "operation": op}
        assignee = observed["fields"]["assignee"] or {}
        if not isinstance(assignee, dict):
            return {"status": "unknown", "operation": op}
        if assignee.get("key") != candidate:
            return {"status": "unknown", "operation": op, "reason": "assignee_unconfirmed"}
        with self.db:
            changed = self.db.execute("UPDATE operations SET state='assigned' WHERE scope=? AND issue=? AND op=? "
                                      "AND state='pending'", (self.scope, key, op)).rowcount
            if not changed:
                state = self.db.execute("SELECT state FROM operations WHERE scope=? AND issue=? AND op=?",
                                        (self.scope, key, op)).fetchone()
                return {"status": state[0] if state else "unknown", "operation": op}
        return {"status": "assigned", "operation": op, "candidate": candidate}

    def process(self, key):
        if self.settings.mode() != "auto":
            return manual("pilot_disabled")
        budget = self.budget()
        pending = self.db.execute("SELECT op FROM operations "
                                  "WHERE scope=? AND issue=? AND state='pending'", (self.scope, key)).fetchone()
        if pending:
            return {"status": "unknown", "operation": pending[0], "reason": "manual_review_required"}
        try:
            issue, reason = self.inputs(key, budget)
        except DeadlineExceeded:
            return manual("jira_budget_exhausted")
        except (JiraError, KeyError, TypeError, ValueError):
            return manual("jira_unavailable")
        if reason:
            return manual(reason)
        version = jira_version(issue.updated)

        def handoff(reason, unsent_op=None):
            with self.db:
                if unsent_op is not None:
                    removed = self.db.execute("DELETE FROM operations WHERE scope=? AND op=? AND state='pending'",
                                              (self.scope, unsent_op)).rowcount
                    if removed:
                        self.db.execute("DELETE FROM decision_sources WHERE scope=? AND op=?",
                                        (self.scope, unsent_op))
                        self.db.execute("DELETE FROM mcp_assignments WHERE scope=? AND op=?", (self.scope, unsent_op))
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
            label, candidates, workers, references = before
            if self.settings.mode() != "auto":
                return manual("pilot_disabled")
            retry_after = self.reserve_model_call(budget)
            if retry_after is not None:
                return {"status": "deferred", "reason": "llm_rate_limit", "retry_after_seconds": retry_after}
            choice = self.selection.choose(label, candidates, budget)
            if choice is None:
                return handoff("llm_manual")
            current, reason = self.inputs(key, budget)
            if reason or current != issue:
                return handoff(reason or "issue_changed")
            after, reason = self.evidence(current, budget)
            if reason or before != after:
                return handoff(reason or "issue_changed")
            # A successful command requires one Jira request to verify the assignee.
            budget.require(2)
        except LLMError as error:
            return handoff(error.reason)
        except DeadlineExceeded:
            return handoff("jira_budget_exhausted")
        except (JiraError, KeyError, TypeError, ValueError):
            return handoff("jira_unavailable")
        if self.settings.mode() != "auto":
            return manual("pilot_disabled")
        worker = workers[choice["candidate"]]
        selected = [references[ref] for ref in choice["sources"]]
        op = str(uuid4())
        with self.db:
            inserted = self.db.execute(
                "INSERT OR IGNORE INTO operations "
                "SELECT ?,?,?,?,?,'pending' WHERE NOT EXISTS "
                "(SELECT 1 FROM operations WHERE scope=? AND issue=? AND state='pending')",
                (self.scope, key, version, worker, op, self.scope, key)).rowcount
            if not inserted:
                return {"status": "in_progress"}
            self.db.execute("INSERT INTO mcp_assignments VALUES(?,?,?)", (self.scope, op, self.mcp.actor))
            self.db.execute("DELETE FROM manual_reviews WHERE scope=? AND issue=? AND version=?",
                            (self.scope, key, version))
            for source, _ in selected:
                self.db.execute("INSERT INTO decision_sources VALUES(?,?,?,?,?,?)",
                                (self.scope, op, source.key, source.id, source.updated.isoformat(),
                                 " / ".join(source.completion.label)))
        if self.settings.mode() != "auto":
            return handoff("pilot_disabled", unsent_op=op)
        dispatched = Event()
        try:
            # Resolve the current Jira login and read the target last, after verifying the evidence.
            login = self.reader.eligible(key, worker, self.settings.candidate_group,
                                         self.settings.reader_token, budget)
            if not login or not self.reader.can_assign(key, self.token, budget):
                return handoff("assign_permission", unsent_op=op)
            if self.reader.issue(key, self.token, budget) != issue:
                return handoff("issue_changed", unsent_op=op)
            if self.settings.mode() != "auto":
                return handoff("pilot_disabled", unsent_op=op)
            budget.require(2)
            self.mcp.assign(key, login, budget, on_dispatch=dispatched.set)
            return self.confirm_assignment(key, worker, op, budget)
        except DeadlineExceeded:
            reason = "jira_budget_exhausted"
        except (JiraError, KeyError, TypeError, ValueError):
            reason = "receipt_unavailable" if dispatched.is_set() else "jira_unavailable"
        if dispatched.is_set():
            return {"status": "unknown", "operation": op, "reason": reason}
        return handoff(reason, unsent_op=op)

    def pending_batch(self):
        cursor = self.db.execute("SELECT last_rowid FROM receipt_cursors WHERE scope=?", (self.scope,)).fetchone()
        last = cursor[0] if cursor else 0
        query = ("SELECT rowid,issue,op FROM operations WHERE scope=? AND state='pending' "
                 "AND rowid>? ORDER BY rowid LIMIT ?")
        rows = self.db.execute(query, (self.scope, last, MAX_PENDING_PER_PASS)).fetchall()
        if not rows and last:
            rows = self.db.execute(query, (self.scope, 0, MAX_PENDING_PER_PASS)).fetchall()
        return rows

    def once(self):
        if self.settings.mode() != "auto":
            return [{"status": "off"}]
        results = []
        checked = set()
        for rowid, key, op in self.pending_batch():
            results.append({"issue": key, "status": "unknown", "operation": op, "reason": "manual_review_required"})
            checked.add(key)
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO receipt_cursors VALUES(?,?)", (self.scope, rowid))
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
                                jql=query + " ORDER BY key ASC", fields="key", maxResults=MAX_ASSIGNMENT_MODEL_CALLS)
        keys = [row["key"] for row in page["issues"]]
        if len(keys) > MAX_ASSIGNMENT_MODEL_CALLS or len(set(keys)) != len(keys):
            raise ValueError("Invalid queue page")
        for key in keys:
            if not ISSUE_KEY.fullmatch(key) or not key.startswith(settings.project + "-"):
                raise ValueError("Invalid queue result")
            if key not in checked:
                try:
                    result = self.process(key)
                except DeadlineExceeded:
                    result = manual("jira_budget_exhausted")
                except (JiraError, ValueError, KeyError, TypeError):
                    result = manual("jira_unavailable")
                results.append(dict(result, issue=key))
                if result["status"] == "deferred":
                    break
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO cursors VALUES(?,?)", (self.scope, key))
        if not keys:
            with self.db:
                self.db.execute("DELETE FROM cursors WHERE scope=?", (self.scope,))
        return results


if __name__ == "__main__":
    raise SystemExit("Run /jira-route from a local Hermes session.")
