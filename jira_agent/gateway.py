"""Local Jira simulator. One SQLite transaction owns each assignment decision and effect."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager

from .model import LocalModel
from .router import MIN_CARDS, SENSITIVE_ACTIONS, completed_work


PROJECT = "DEMO"
READERS = {"router", "manager"}


def _encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class MockJira:
    """Persist synthetic Jira and host state in one local database for the demo."""

    def __init__(self, path, dataset):
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, isolation_level=None, check_same_thread=False,
                                   timeout=10)
        self._db.row_factory = sqlite3.Row
        try:
            with self._transaction():
                version = self._db.execute("PRAGMA user_version").fetchone()[0]
                if version == 0:
                    self._seed(dataset)
                elif version != 1:
                    raise ValueError("Unsupported simulator database version")
        except BaseException:
            self._db.close()
            raise

    @contextmanager
    def _transaction(self, *, write=True):
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            try:
                yield
                self._db.commit()
            except BaseException:
                self._db.rollback()
                raise

    def _seed(self, dataset):
        statements = (
            "CREATE TABLE people (id TEXT PRIMARY KEY, active INTEGER, member INTEGER)",
            "CREATE TABLE issues (key TEXT PRIMARY KEY, body TEXT NOT NULL, "
            "assignee TEXT, version INTEGER NOT NULL)",
            "CREATE TABLE history (key TEXT PRIMARY KEY, project TEXT, closed INTEGER, "
            "shared INTEGER, body TEXT NOT NULL)",
            "CREATE INDEX history_pages ON history(project, shared, closed, key)",
            "CREATE TABLE history_revision (rev INTEGER NOT NULL)",
            "INSERT INTO history_revision VALUES (0)",
            "CREATE TABLE plans (key TEXT PRIMARY KEY, body TEXT NOT NULL)",
            "CREATE TABLE operations (id TEXT PRIMARY KEY, payload TEXT NOT NULL, status TEXT)",
            "CREATE TABLE changes (seq INTEGER PRIMARY KEY, key TEXT, actor TEXT, employee TEXT)",
            "CREATE TABLE calls (key TEXT PRIMARY KEY, n INTEGER NOT NULL)",
        )
        for statement in statements:
            self._db.execute(statement)
        self._db.executemany("INSERT INTO people VALUES (?,?,?)", (
            (p["id"], p["active"], p["group"]) for p in dataset["people"]
        ))
        self._db.executemany("INSERT INTO issues VALUES (?,?,?,?)", (
            (i["key"], _encode(i), i.get("assignee"), i.get("version", 0))
            for i in dataset["issues"]
        ))
        cards = {}
        conflict = False
        for card in dataset["history"]:
            logs = {}
            for entry in card["worklogs"]:
                previous = logs.setdefault(entry["id"], entry)
                conflict |= previous != entry
            normalized = dict(card, worklogs=list(logs.values()))
            conflict |= cards.setdefault(card["key"], normalized) != normalized
        if conflict:
            self._db.execute("UPDATE history_revision SET rev=-1")
        self._db.executemany("INSERT INTO history VALUES (?,?,?,?,?)", (
            (h["key"], h["project"], h["closed"], READERS.issubset(h["readers"]), _encode(h))
            for h in cards.values()
        ))
        self._db.execute("PRAGMA user_version=1")

    def close(self):
        with self._lock:
            self._db.close()

    def _issue(self, key):
        row = self._db.execute("SELECT * FROM issues WHERE key=?", (key,)).fetchone()
        if row is None:
            raise KeyError(key)
        issue = json.loads(row["body"])
        if issue["project"] != PROJECT:
            raise PermissionError("Project outside the routing scope")
        issue.update(assignee=row["assignee"], version=row["version"])
        return issue

    def issue(self, key):
        with self._transaction(write=False):
            return self._issue(key)

    def members(self):
        with self._transaction(write=False):
            return [r[0] for r in self._db.execute(
                "SELECT id FROM people WHERE active AND member ORDER BY id"
            )]

    def history_revision(self):
        with self._transaction(write=False):
            revision = self._db.execute("SELECT rev FROM history_revision").fetchone()[0]
            if revision < 0:
                raise OSError("Conflicting synthetic history")
            return revision

    def history_page(self, key, offset, limit):
        if offset < 0 or limit < 1:
            raise ValueError("Invalid history page")
        with self._transaction(write=False):
            issue = self._issue(key)
            failure = issue.get("fail_page")
            if (failure == 0 and offset == 0) or (failure == 1 and offset > 0):
                raise OSError("Simulated unavailable history page")
            records = self._db.execute(
                "SELECT body FROM history WHERE project=? AND shared=1 AND closed<? "
                "ORDER BY closed, key LIMIT ? OFFSET ?",
                (PROJECT, issue["created"], limit + 1, offset),
            ).fetchall()
            rows = []
            for record in records[:limit]:
                row = json.loads(record[0])
                row["changes"] = [c for c in row["changes"] if c["at"] < issue["created"]]
                row["worklogs"] = [w for w in row["worklogs"]
                                   if READERS.issubset(w["readers"]) and w["recorded"] < issue["created"]]
                rows.append(row)
            following = offset + limit if len(records) > limit else None
            return rows, following

    def _history(self, key):
        record = self._db.execute(
            "SELECT body FROM history WHERE key=? AND project=?", (key, PROJECT)
        ).fetchone()
        return None if record is None else json.loads(record[0])

    @staticmethod
    def _worklog(history, worklog_id, readers):
        if history is None or not readers.issubset(history["readers"]):
            return None
        matches = [w for w in history["worklogs"] if w["id"] == worklog_id]
        if len(matches) == 1 and readers.issubset(matches[0]["readers"]):
            return matches[0]
        return None

    def reference_visible(self, history_key, worklog_id, viewer):
        with self._transaction(write=False):
            return self._worklog(self._history(history_key), worklog_id, {viewer}) is not None

    def revoke(self, history_key, worklog_id=None):
        """Synthetic administrative event revoking the source for every reader."""
        with self._transaction():
            history = self._history(history_key)
            if history is None:
                raise KeyError(history_key)
            if worklog_id is None:
                history["readers"] = []
            else:
                entry = next((w for w in history["worklogs"] if w["id"] == worklog_id), None)
                if entry is None:
                    raise KeyError(worklog_id)
                entry["readers"] = []
            self._db.execute("UPDATE history SET shared=?,body=? WHERE key=?",
                             (READERS.issubset(history["readers"]), _encode(history), history_key))
            self._db.execute("UPDATE history_revision SET rev=rev+1 WHERE rev >= 0")

    def _supports(self, key, worklog_id, employee, created, label):
        history = self._history(key)
        if (self._worklog(history, worklog_id, READERS) is None
                or LocalModel().classify(history["text"]) != label):
            return False
        history["worklogs"] = [w for w in history["worklogs"] if READERS.issubset(w["readers"])]
        return completed_work(history, created) == (employee, worklog_id)

    def _evidence_valid(self, plan, issue, employee, refs):
        label = LocalModel().classify(issue["text"])
        if (not label or label[0] in SENSITIVE_ACTIONS or len(refs) < MIN_CARDS
                or not plan.get("sources")):
            return False
        winner_refs = []
        seen = set()
        for source in plan["sources"]:
            if not isinstance(source, list) or len(source) != 3:
                return False
            key, worklog_id, author = source
            if key in seen or author not in issue["eligible"]:
                return False
            if key == issue["key"] or not self._supports(key, worklog_id, author, issue["created"], label):
                return False
            if author == employee:
                winner_refs.append([key, worklog_id])
            seen.add(key)
        return sorted(refs) == sorted(winner_refs)

    def _plan(self, key):
        row = self._db.execute("SELECT body FROM plans WHERE key=?", (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    def decision(self, key):
        with self._transaction(write=False):
            return self._plan(key)

    def reserve(self, key, decision):
        with self._transaction():
            self._issue(key)
            self._db.execute("INSERT OR IGNORE INTO plans VALUES (?,?)", (key, _encode(decision)))
            return self._plan(key)

    def claim(self, key):
        with self._transaction():
            plan = self._plan(key)
            if plan is None or plan.get("status") != "prepared":
                return False
            plan["status"] = "sending"
            self._db.execute("UPDATE plans SET body=? WHERE key=?", (_encode(plan), key))
            return True

    def finish(self, key, decision):
        with self._transaction():
            plan = self._plan(key)
            if plan is not None and plan.get("status") in {"prepared", "sending"}:
                self._db.execute("UPDATE plans SET body=? WHERE key=?", (_encode(decision), key))

    def _effect(self, key, employee, actor):
        self._db.execute("UPDATE issues SET assignee=?,version=version+1 WHERE key=?",
                         (employee, key))
        self._db.execute("INSERT INTO changes(key,actor,employee) VALUES (?,?,?)",
                         (key, actor, employee))

    def manual_assign(self, key, employee):
        with self._transaction():
            issue = self._issue(key)
            if employee is not None:
                person = self._db.execute("SELECT active FROM people WHERE id=?", (employee,)).fetchone()
                if employee not in issue["eligible"] or person is None or not person[0]:
                    raise PermissionError("Employee cannot be assigned to this issue")
            self._effect(key, employee, "human")

    def effects(self, key):
        with self._transaction(write=False):
            self._issue(key)
            return [dict(row) for row in self._db.execute(
                "SELECT actor,employee FROM changes WHERE key=? ORDER BY seq", (key,)
            )]

    def attempts(self, key):
        with self._transaction(write=False):
            self._issue(key)
            row = self._db.execute("SELECT n FROM calls WHERE key=?", (key,)).fetchone()
            return row[0] if row else 0

    def operation(self, operation_id):
        with self._transaction(write=False):
            row = self._db.execute("SELECT payload,status FROM operations WHERE id=?",
                                   (operation_id,)).fetchone()
            if row is None:
                return None
            payload = json.loads(row["payload"])
            return {"key": payload["key"], "employee": payload["employee"], "status": row["status"]}

    def assign(self, key, employee, expected_version, operation_id, evidence):
        """Only a claimed, unchanged host decision can authorize one local effect."""
        refs = [list(ref) for ref in evidence]
        payload = _encode(dict(key=key, employee=employee, version=expected_version, evidence=refs))
        with self._transaction():
            self._db.execute("INSERT INTO calls VALUES (?,1) ON CONFLICT(key) "
                             "DO UPDATE SET n=n+1", (key,))
            previous = self._db.execute("SELECT * FROM operations WHERE id=?",
                                        (operation_id,)).fetchone()
            if previous is not None:
                return previous["status"] if previous["payload"] == payload else "conflict"
            plan = self._plan(key)
            if (not plan or plan.get("status") != "sending"
                    or plan.get("operation_id") != operation_id or plan.get("candidate") != employee
                    or plan.get("version") != expected_version or plan.get("evidence") != refs):
                return "denied"
            try:
                issue = self._issue(key)
            except (KeyError, PermissionError):
                return "denied"
            member = self._db.execute("SELECT id FROM people WHERE id=? AND active AND member",
                                      (employee,)).fetchone()
            revision = self._db.execute("SELECT rev FROM history_revision").fetchone()[0]
            if issue["version"] != expected_version or issue["assignee"] is not None:
                status = "conflict"
            elif (revision < 0 or revision != plan.get("history_revision") or member is None or employee not in issue["eligible"]
                  or not self._evidence_valid(plan, issue, employee, refs)):
                status = "denied"
            else:
                self._effect(key, employee, "simulator")
                status = "assigned"
            self._db.execute("INSERT INTO operations VALUES (?,?,?)", (operation_id, payload, status))
            return status
