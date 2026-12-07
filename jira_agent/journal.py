"""Routing decision facts shared between the scheduler and the read-only chat."""

from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit


def _queue_key(url, project):
    endpoint = urlsplit(url)
    host = endpoint.hostname
    if not host or endpoint.scheme != "https" or endpoint.username is not None or endpoint.query or endpoint.fragment:
        raise ValueError("Invalid Jira queue URL")
    authority = f"[{host}]" if ":" in host else host
    if endpoint.port not in (443, None):
        authority += f":{endpoint.port}"
    return f"https://{authority}{endpoint.path.rstrip('/')}|{project}"


class JournalQueue:
    """Write one queue key and look up historical spellings without rewriting audit rows."""

    def __init__(self, database, url, project):
        self.key = _queue_key(url, project)
        aliases = {self.key}
        if database is not None:
            scoped_tables = {"operations", "manual_reviews", "decision_sources", "mcp_assignments",
                             "manual_resolutions", "cursors", "receipt_cursors", "assignment_deferrals"}
            tables = {name for name, in database.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for table in sorted(scoped_tables & tables):
                for spelling, in database.execute(f"SELECT DISTINCT scope FROM {table}"):
                    if not isinstance(spelling, str):
                        continue
                    old_url, _, old_project = spelling.rpartition("|")
                    if old_project == project and _queue_key(old_url, project) == self.key:
                        aliases.add(spelling)
        self.aliases = tuple(sorted(aliases))
        self.matches = "scope IN (" + ",".join("?" for _ in self.aliases) + ")"


def issue_version(updated):
    return str((updated - datetime(1970, 1, 1, tzinfo=timezone.utc)) // timedelta(milliseconds=1))


def prepare_journal(database):
    # Additive migration. Preserve operations and audit data from earlier workers.
    database.execute("""CREATE TABLE IF NOT EXISTS decision_sources (
        scope TEXT, op TEXT, issue TEXT, source_id TEXT, updated TEXT, label TEXT,
        PRIMARY KEY(scope, op, issue))""")
    database.execute("""CREATE TABLE IF NOT EXISTS manual_reviews (
        scope TEXT, issue TEXT, version TEXT, reason TEXT,
        PRIMARY KEY(scope, issue, version))""")
    database.execute("""CREATE TABLE IF NOT EXISTS manual_resolutions (
        scope TEXT NOT NULL, op TEXT NOT NULL, issue TEXT NOT NULL, reviewer TEXT NOT NULL,
        outcome TEXT NOT NULL, reason TEXT NOT NULL, resolved_at TEXT NOT NULL,
        PRIMARY KEY(scope, op))""")
    # Keep the existing table name to preserve the pending-operation cursor.
    database.execute("""CREATE TABLE IF NOT EXISTS receipt_cursors (
        scope TEXT PRIMARY KEY, last_rowid INTEGER NOT NULL)""")
    database.execute("""CREATE TABLE IF NOT EXISTS mcp_assignments (
        scope TEXT NOT NULL, op TEXT NOT NULL, actor TEXT NOT NULL,
        PRIMARY KEY(scope, op))""")
    database.execute("CREATE TABLE IF NOT EXISTS assignment_model_calls (started_at REAL NOT NULL)")
    database.execute("""CREATE TABLE IF NOT EXISTS assignment_deferrals (
        scope TEXT NOT NULL, issue TEXT NOT NULL, actor TEXT NOT NULL, retry_at REAL NOT NULL,
        PRIMARY KEY(scope, issue, actor))""")
