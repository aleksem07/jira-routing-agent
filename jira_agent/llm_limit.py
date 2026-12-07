"""Rolling request quotas for the synthetic demo and Hermes."""

from collections import deque
from math import ceil
from time import monotonic, time


MAX_MODEL_CALLS = 20
MODEL_WINDOW_SECONDS = 60


class SyntheticRequestLimit:
    """Track sends in one sequential demo run."""

    def __init__(self):
        self.sent_at = deque()

    def can_send(self):
        cutoff = monotonic() - MODEL_WINDOW_SECONDS
        while self.sent_at and self.sent_at[0] <= cutoff:
            self.sent_at.popleft()
        return len(self.sent_at) < MAX_MODEL_CALLS

    def record_send(self):
        # Sending can take time or fail after reaching the gateway.
        self.sent_at.append(monotonic())

    def seconds_until_slot(self):
        if len(self.sent_at) < MAX_MODEL_CALLS:
            return 0
        return max(0, self.sent_at[0] + MODEL_WINDOW_SECONDS - monotonic())


def deferred_model_wait(database, queue, issue, actor):
    row = database.execute(f"SELECT MAX(retry_at) FROM assignment_deferrals WHERE {queue.matches} AND issue=? AND actor=?",
                           (*queue.aliases, issue, actor)).fetchone()
    if row[0] is not None:
        remaining = row[0] - time()
        if remaining > 0:
            return ceil(remaining)
    return None


def reserve_model_call(database, budget, scope, issue, actor):
    """Reserve a shared slot, or return the seconds until one is available."""
    with database:
        # Serialize reservations across workers using this journal.
        database.execute("BEGIN IMMEDIATE")
        budget.check()
        now = time()
        database.execute("DELETE FROM assignment_model_calls WHERE started_at <= ?", (now - MODEL_WINDOW_SECONDS,))
        count, oldest = database.execute("SELECT COUNT(*), MIN(started_at) FROM assignment_model_calls").fetchone()
        if count >= MAX_MODEL_CALLS:
            retry_at = oldest + MODEL_WINDOW_SECONDS
            database.execute("DELETE FROM assignment_deferrals WHERE retry_at <= ?", (now,))
            database.execute("INSERT OR REPLACE INTO assignment_deferrals VALUES(?,?,?,?)",
                             (scope, issue, actor, retry_at))
            return ceil(retry_at - now)
        database.execute("INSERT INTO assignment_model_calls VALUES (?)", (now,))
    return None
