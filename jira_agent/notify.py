"""Poll a Jira queue and deliver its routing decisions as private messages."""
import argparse
import json
import os
import sqlite3
import stat
import time
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from uuid import uuid4

from .jira_read import (
    ISSUE_KEY, TOKEN, Budget, DeadlineExceeded, DeadlineRunner, JiraAccessDenied, JiraError,
    JiraReader, JiraUnavailable, parse_json, timestamp,
)
from .journal import JournalQueue
from .message_gateway import GatewayBusy, MessageGateway
from .pilot import POLICY_VERSION, Pilot, Settings, Snapshot, _identifier
from .router import MANUAL_HINTS

PAGE_SIZE = 20
QUEUE_LIMIT = 100
BATCH_SIZE = 10


def read_duty(path):
    """The roster is managed by the operator and replaced atomically on shift changes."""
    if not path.is_absolute():
        raise ValueError("Use an absolute duty roster path")
    with path.open("rb") as stream:
        mode = os.fstat(stream.fileno()).st_mode
        if not stat.S_ISREG(mode) or mode & 0o022:
            raise ValueError("Use an operator-managed duty roster")
        raw = stream.read(1025)
    if len(raw) > 1024:
        raise ValueError("Invalid duty roster")
    row = parse_json(raw)
    if not isinstance(row, dict) or set(row) != {"jira_user", "recipient"}:
        raise ValueError("Invalid duty roster")
    return _identifier(row["jira_user"]), _identifier(row["recipient"])


@contextmanager
def worker_lock(path, lane):
    with path.with_name(path.name + "." + lane + ".lock").open("a") as stream:
        flock(stream, LOCK_EX | LOCK_NB)
        yield


def initialize(db, scope, started):
    with db:
        db.execute("""CREATE TABLE IF NOT EXISTS notification_queue (
            singleton INTEGER PRIMARY KEY CHECK(singleton=1), scope TEXT NOT NULL, started TEXT NOT NULL,
            cursor TEXT NOT NULL DEFAULT '', retry_at REAL NOT NULL DEFAULT 0, gateway TEXT)""")
        db.execute("""INSERT OR IGNORE INTO notification_queue(singleton, scope, started)
                      VALUES(1,?,?)""", (scope, started.isoformat()))
        row = db.execute("SELECT scope FROM notification_queue").fetchone()
        if row != (scope,):
            raise ValueError("A separate notification database is required for this queue")
        db.execute("""CREATE TABLE IF NOT EXISTS notifications (
            issue_id TEXT PRIMARY KEY, issue_key TEXT NOT NULL, event TEXT UNIQUE NOT NULL,
            state TEXT NOT NULL DEFAULT 'pending', due REAL NOT NULL DEFAULT 0,
            queued_at REAL NOT NULL, delivered_at REAL, recipient TEXT, version TEXT, policy TEXT, reason TEXT, receipt TEXT)""")


class Notifications:
    def __init__(self, pilot, db, duty, actor_token=None):
        if actor_token is not None and not TOKEN.fullmatch(actor_token):
            raise ValueError("Invalid read-only operator token")
        self.pilot, self.db, self.duty, self.token = pilot, db, duty, actor_token
        self.settings, self.reader = pilot.settings, pilot.reader
        self.jira_runner = DeadlineRunner("notification-jira")

    def budget(self):
        return Budget(time.monotonic() + self.settings.deadline, self.settings.max_requests, self.jira_runner)

    def poll(self):
        if self.settings.mode() != "operator":
            return 0
        since, cursor = self.db.execute("SELECT started,cursor FROM notification_queue").fetchone()
        active, = self.db.execute("SELECT count(*) FROM notifications WHERE state != 'delivered'").fetchone()
        size = min(PAGE_SIZE, QUEUE_LIMIT - active)
        if size <= 0:
            return 0
        s, budget = self.settings, self.budget()
        if (self.reader.identity(s.reader_token, budget) != s.reader_key
                or not self.reader.read_only(s.project, s.reader_token, budget)):
            raise JiraAccessDenied
        query = f'project="{s.project}" AND issuetype={s.issue_type} AND status={s.open_status} AND assignee IS EMPTY'
        if cursor:
            if not ISSUE_KEY.fullmatch(cursor) or not cursor.startswith(s.project + "-"):
                raise ValueError("Invalid notification cursor")
            query += f' AND key > "{cursor}"'
        page = self.reader._get("search", s.reader_token, budget, jql=query + " ORDER BY key ASC",
                                fields="created", maxResults=size)
        rows = page["issues"]
        if not isinstance(rows, list) or len(rows) > size:
            raise ValueError("Invalid Jira notification page")
        inserted = 0
        with self.db:
            for row in rows:
                key, issue_id = row["key"], row["id"]
                if (not ISSUE_KEY.fullmatch(key) or not key.startswith(s.project + "-")
                        or not isinstance(issue_id, str) or not issue_id.isascii() or not issue_id.isdigit()):
                    raise ValueError("Invalid Jira notification issue")
                if timestamp(row["fields"]["created"]) >= timestamp(since):
                    inserted += self.db.execute("""INSERT OR IGNORE INTO notifications(issue_id,issue_key,event,queued_at,due)
                        VALUES(?,?,?,?,?)""", (issue_id, key, uuid4().hex, time.time(), time.time())).rowcount
            self.db.execute("UPDATE notification_queue SET cursor=?", (rows[-1]["key"] if len(rows) == size else "",))
        return inserted

    def prepare(self, issue_id, key):
        """Rebuild the decision from current data just before delivery, including on retries."""
        if self.settings.mode() != "operator":
            return None
        duty = self.duty()
        budget = self.budget()
        viewer, group = self.pilot.authorize_viewer(self.token, "operator", budget)
        s, reader = self.settings, self.reader
        if viewer != duty[0] or not reader.read_only(s.project, self.token, budget):
            return None
        issue = reader.issue(key, self.token, budget)
        if issue.id != issue_id:
            return None
        status, result = self.pilot.decide(key, self.token, viewer, group, budget)
        reason = result["reason"]
        if reason == "jira_unavailable":
            raise JiraUnavailable
        if status != "200 OK" or (result["status"] != "recommended" and reason not in MANUAL_HINTS):
            return None
        if (reader.issue(key, s.reader_token, budget) != issue or reader.issue(key, self.token, budget) != issue
                or self.pilot.authorize_viewer(self.token, "operator", budget)[0] != viewer
                or not reader.read_only(s.project, self.token, budget)
                or self.settings.mode() != "operator" or self.duty() != duty):
            return None
        budget.check()
        if result["status"] == "recommended":
            note = "Рекомендуемый исполнитель: " + _identifier(result["candidate"])
        else:
            note = "Ручной разбор. " + MANUAL_HINTS[reason]
        return duty[1], issue.updated.isoformat(), reason, f"{key} — {note}\n{s.base_url.rstrip('/')}/browse/{key}"

    def deliver(self, gateway=None):
        """One locked batch. An interrupted or unacknowledged POST becomes receipt-only."""
        if self.settings.mode() != "operator":
            return []
        now = time.time()
        retry_at, = self.db.execute("SELECT retry_at FROM notification_queue").fetchone()
        if gateway is not None and retry_at > now:
            return []
        rows = self.db.execute("""SELECT issue_id,issue_key,event,state,recipient FROM notifications
            WHERE state != 'delivered' AND due <= ? ORDER BY due,rowid LIMIT ?""", (now, BATCH_SIZE)).fetchall()
        results = []
        for issue_id, key, event, state, recipient in rows:
            if self.settings.mode() != "operator":
                break
            message = None
            if state == "pending":
                try:
                    prepared = self.prepare(issue_id, key)
                except JiraAccessDenied:
                    prepared = None
                except (DeadlineExceeded, JiraUnavailable):
                    if gateway is not None:
                        with self.db:
                            self.db.execute("UPDATE notifications SET due=? WHERE event=?", (time.time() + 60, event))
                    results.append(dict(event=event, state="deferred", reason="jira_unavailable"))
                    continue
                if prepared is None:
                    # Rediscovery is safe: this event has never been submitted.
                    if gateway is not None:
                        with self.db:
                            self.db.execute("DELETE FROM notifications WHERE event=?", (event,))
                    results.append(dict(event=event, state="withheld"))
                    continue
                recipient, version, reason, message = prepared
                if gateway is None:
                    results.append(dict(event=event, issue=key, reason=reason, message=message))
                    continue
                with self.db:
                    self.db.execute("""UPDATE notifications SET state='unknown',recipient=?,version=?,
                        policy=?,reason=? WHERE event=?""", (recipient, version, POLICY_VERSION, reason, event))
            elif gateway is None:
                continue
            try:
                receipt = gateway.request(event, recipient, message)
            except GatewayBusy as error:
                with self.db:
                    self.db.execute("UPDATE notification_queue SET retry_at=?", (error.retry_at,))
                    self.db.execute("UPDATE notifications SET state=?,due=? WHERE event=?",
                                    (state, error.retry_at, event))
                break
            with self.db:
                state = "delivered" if receipt else "unknown"
                self.db.execute("UPDATE notifications SET state=?,receipt=?,delivered_at=?,due=? WHERE event=?",
                                (state, receipt, time.time() if receipt else None, time.time() + 60, event))
            results.append(dict(event=event, state=state))
            if not receipt:
                break
        return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("poll", "preview", "deliver"))
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        env = os.environ
        settings = Settings.from_environment(env)
        if settings.mode() != "operator":
            print('{"status":"off"}')
            return 0
        path = Path(env["JIRA_NOTIFY_STATE_DB"])
        if not path.is_absolute() or path.parent.stat().st_mode & 0o077:
            raise ValueError("Use a private state directory")
        gateway = None
        if args.action == "deliver":
            gateway = MessageGateway(env["JIRA_NOTIFY_GATEWAY_URL"], env["JIRA_NOTIFY_GATEWAY_TOKEN"])
        reader = JiraReader(settings.base_url, settings.completion_field)
        pilot = Pilot(settings, Snapshot.load(settings), reader)
        scope = JournalQueue(None, settings.base_url, settings.project).key
        with worker_lock(path, "poll" if args.action == "poll" else "delivery"), closing(sqlite3.connect(path)) as db:
            initialize(db, scope, datetime.now(timezone.utc))
            if gateway:
                url = env["JIRA_NOTIFY_GATEWAY_URL"].rstrip("/")
                with db:
                    db.execute("UPDATE notification_queue SET gateway=? WHERE gateway IS NULL", (url,))
                    if db.execute("SELECT gateway FROM notification_queue").fetchone() != (url,):
                        raise ValueError("Gateway changed; reconcile previous deliveries first")
            worker = Notifications(pilot, db, lambda: read_duty(Path(env["JIRA_NOTIFY_DUTY_FILE"])),
                                   env["JIRA_NOTIFY_VIEWER_TOKEN"] if args.action != "poll" else None)
            output = {"queued": worker.poll()} if args.action == "poll" else worker.deliver(gateway)
        print(json.dumps(output, ensure_ascii=False))
        return 0
    except BlockingIOError:
        print('{"status":"busy"}')
        return 0
    except (OSError, sqlite3.Error, JiraError, ValueError, TypeError, KeyError):
        parser.exit(1, "Проверьте настройки уведомлений, доступ на чтение и состояние очереди.\n")


if __name__ == "__main__":
    raise SystemExit(main())
