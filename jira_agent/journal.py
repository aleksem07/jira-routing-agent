"""Routing decision facts shared between the scheduler and the read-only chat."""

from datetime import datetime, timedelta, timezone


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
