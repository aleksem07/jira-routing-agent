"""Access, admission and private event records for one synthetic web stand."""
import hashlib
import hmac
import json
import math
import os
import re
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from time import monotonic, sleep
from uuid import uuid4

from .demo import DATASETS
from .llm import LLMError


class Credentials:
    def __init__(self, rows):
        self.tokens = {}
        subjects = set()
        for row in rows:
            subject, role, digest = row["subject"], row["role"], row["sha256"]
            if (not re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", subject) or role not in {"reader", "operator"}
                    or not re.fullmatch(r"[0-9a-f]{64}", digest) or digest in self.tokens or subject in subjects):
                raise ValueError("Invalid stand credential registry")
            self.tokens[digest] = subject, role
            subjects.add(subject)
        if not subjects:
            raise ValueError("Empty stand credential registry")

    def authenticate(self, header):
        scheme, _, token = header.partition(" ")
        if scheme.lower() != "bearer" or not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", token):
            return None
        digest = hashlib.sha256(token.encode("ascii")).hexdigest()
        return next((identity for key, identity in self.tokens.items() if hmac.compare_digest(key, digest)), None)


class Busy(Exception):
    def __init__(self, seconds):
        self.seconds = max(1, math.ceil(seconds))


class Admission:
    def __init__(self, clock=monotonic):
        self.clock = clock
        self.lock = Lock()
        self.slots = {"ask": Lock(), "distribute": Lock()}
        self.last_run = {}
        self.sends = {"ask": deque(), "distribute": deque()}

    @contextmanager
    def enter(self, lane, subject):
        with self.lock:
            now = self.clock()
            if lane == "distribute" and subject in self.last_run:
                remaining = self.last_run[subject] + 60 - now
                if remaining > 0:
                    raise Busy(remaining)
            if not self.slots[lane].acquire(blocking=False):
                raise Busy(1)
            if lane == "distribute":
                self.last_run[subject] = now
        try:
            yield
        finally:
            self.slots[lane].release()

    def before_send(self, lane, deadline):
        # Disjoint budgets reserve four of twenty sends per rolling minute for chat.
        while True:
            with self.lock:
                now = self.clock()
                if now >= deadline:
                    raise LLMError("llm_deadline_exceeded")
                sends = self.sends[lane]
                while sends and sends[0] <= now - 60:
                    sends.popleft()
                if len(sends) < (4 if lane == "ask" else 16):
                    sends.append(now)
                    return deadline - now
                wait = sends[0] + 60 - now
            if lane == "ask":
                raise Busy(wait)
            if now + wait >= deadline:
                raise LLMError("llm_deadline_exceeded")
            sleep(wait)


class RunLog:
    def __init__(self, directory, subject, version):
        self.run_id = uuid4().hex
        path = Path(directory) / (self.run_id + ".jsonl")
        self.stream = os.fdopen(
            os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8")
        self.subject = subject
        self.decision_id = None
        try:
            self.event("run_started", dataset_version=version, sha256=DATASETS[version])
        except BaseException:
            self.stream.close()
            raise

    def event(self, kind, **fields):
        row = dict(event_id=uuid4().hex, event=kind, run_id=self.run_id, initiator=self.subject,
                   executor="simulator", decision_id=self.decision_id, **fields)
        self.stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.stream.flush()

    def begin(self, key):
        self.decision_id = uuid4().hex
        self.event("issue_read", key=key)

    def finish(self, case, plan):
        sources = json.dumps(plan.get("sources", []), separators=(",", ":")).encode()
        self.event("decision", key=case["key"], status=case["status"], reason=case["reason"],
                   source_sha256=hashlib.sha256(sources).hexdigest(), operation_id=plan.get("operation_id"),
                   attempts=case["attempts"], effects=len(case["effects"]))

    def close(self):
        self.stream.close()
