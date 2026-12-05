"""Routing decision facts shared between the scheduler and the read-only chat."""

from datetime import datetime, timedelta, timezone


def issue_version(updated):
    return str((updated - datetime(1970, 1, 1, tzinfo=timezone.utc)) // timedelta(milliseconds=1))


def prepare_journal(database):
    # Additive migration. Preserve operations and receipts from earlier workers.
    database.execute("""CREATE TABLE IF NOT EXISTS decision_sources (
        scope TEXT, op TEXT, issue TEXT, source_id TEXT, updated TEXT, label TEXT,
        PRIMARY KEY(scope, op, issue))""")
    database.execute("""CREATE TABLE IF NOT EXISTS manual_reviews (
        scope TEXT, issue TEXT, version TEXT, reason TEXT,
        PRIMARY KEY(scope, issue, version))""")
