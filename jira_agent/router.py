"""Routing policy. Only the dispatcher can issue an assignment command."""
from __future__ import annotations

from collections import defaultdict
from typing import Optional, Protocol
from uuid import uuid4


class Model(Protocol):
    def classify(self, text: str) -> Optional[tuple[str, str]]: ...


class JiraReader(Protocol):
    def issue(self, key: str) -> dict: ...
    def members(self) -> list[str]: ...
    def history_revision(self) -> int: ...
    def history_page(self, key: str, offset: int, limit: int) -> tuple[list[dict], Optional[int]]: ...
    def reference_visible(self, key: str, worklog: str, viewer: str) -> bool: ...


class JiraWriter(Protocol):
    def assign(self, key: str, employee: str, expected_version: int,
               operation_id: str, evidence: list) -> str: ...
    def operation(self, operation_id: str) -> Optional[dict]: ...


class DecisionStore(Protocol):
    def decision(self, key: str) -> Optional[dict]: ...
    def reserve(self, key: str, decision: dict) -> dict: ...
    def claim(self, key: str) -> bool: ...
    def finish(self, key: str, decision: dict) -> None: ...


class HistoryIncomplete(Exception):
    """The reader cannot certify traversal of the routing scope."""


MANUAL_HINTS = {
    "tie": "Сравните кандидатов с одинаковым опытом.",
    "history_incomplete": "Проверьте период и полноту истории работ.",
    "unclear_request": "Уточните систему и требуемую операцию.",
    "no_confirmed_experience": "Проверьте наличие подтверждённых работ нужного класса.",
    "no_eligible_employee": "Проверьте доступность сотрудников для этой заявки.",
}


def manual(reason: str) -> dict:
    return {"status": "manual", "reason": reason}


def rank_votes(votes):
    if not votes:
        return manual("no_confirmed_experience")
    ranks = {who: (len(items), max(item[2] for item in items))
             for who, items in votes.items()}
    best = max(ranks.values())
    winners = [who for who, rank in ranks.items() if rank == best]
    if len(winners) != 1:
        return manual("tie")
    return prepare_assignment(votes, winners[0])


SENSITIVE_ACTIONS = {"revoke", "unlock", "reset"}
MIN_CARDS = 2


def prepare_assignment(votes, winner):
    return {
        "status": "prepared", "reason": "confirmed_experience", "candidate": winner,
        "counts": {who: len(items) for who, items in votes.items()},
        "evidence": [[card, ref] for card, ref, _ in votes[winner]],
        "sources": [[card, ref, who] for who, items in votes.items() for card, ref, _ in items],
    }


def completed_work(card: dict, cutoff: int):
    """Return one vote only when the eligible work records identify one worker."""
    closed = card["closed"]
    if closed >= cutoff:
        return None
    authors = {}
    for log in sorted(card["worklogs"], key=lambda item: (item["at"], item["id"])):
        if (log["kind"] != "completed" or log["at"] > closed
                or not log["at"] <= log["recorded"] < cutoff):
            continue
        assignments = [e for e in card["changes"] if e["at"] <= log["at"]]
        if not assignments:
            return None
        last_change = max(e["at"] for e in assignments)
        owners = {e["employee"] for e in assignments if e["at"] == last_change}
        if owners != {log["employee"]}:
            return None
        authors.setdefault(log["employee"], log["id"])
    return next(iter(authors.items())) if len(authors) == 1 else None


class Router:
    def __init__(self, source: JiraReader, model: Model, *, project: str = "DEMO",
                 page_size: int = 8, max_pages: int = 64, select=None):
        if min(page_size, max_pages) < 1:
            raise ValueError("Positive pagination limits required")
        self.source = source
        self.model = model
        self.project = project
        self.page_size = page_size
        self.max_pages = max_pages
        self.select = select

    def _revision(self):
        try:
            return self.source.history_revision()
        except OSError as error:
            raise HistoryIncomplete from error

    def _cards(self, key):
        offset = 0
        seen = {}
        for _ in range(self.max_pages):
            try:
                page, following = self.source.history_page(key, offset, self.page_size)
            except OSError as error:
                raise HistoryIncomplete from error
            if len(page) > self.page_size or (following is not None and
                    (not page or type(following) is not int or following != offset + len(page))):
                raise HistoryIncomplete
            for card in page:
                previous = seen.get(card["key"])
                if previous is not None and previous != card:
                    raise HistoryIncomplete
                if previous is None:
                    seen[card["key"]] = card
                    yield card
            if following is None:
                return
            offset = following
        raise HistoryIncomplete

    def propose(self, key: str) -> dict:
        return self.propose_snapshot(self.source.issue(key))

    def propose_snapshot(self, issue: dict) -> dict:
        """Use the same issue snapshot as the caller's optional classification check."""
        key = issue["key"]
        if issue["project"] != self.project:
            return manual("outside_project")
        if issue["assignee"] is not None or issue["version"] != 0:
            return manual("already_handled")
        label = self.model.classify(issue["text"])
        if label is None:
            return manual("unclear_request")
        eligible = set(issue["eligible"]).intersection(self.source.members())
        if not eligible:
            return manual("no_eligible_employee")

        votes = defaultdict(list)
        try:
            revision = self._revision()
            for card in self._cards(key):
                if (card["project"] != self.project or card["key"] == key
                        or self.model.classify(card["text"]) != label):
                    continue
                vote = completed_work(card, issue["created"])
                if vote is not None and vote[0] in eligible:
                    employee, log_id = vote
                    votes[employee].append((card["key"], log_id, card["closed"]))
            if self._revision() != revision:
                raise HistoryIncomplete
        except HistoryIncomplete:
            return manual("history_incomplete")

        result = rank_votes(votes)
        if result["status"] != "prepared":
            return result
        if label[0] in SENSITIVE_ACTIONS:
            return manual("sensitive_action")
        if len(result["evidence"]) < MIN_CARDS:
            return manual("insufficient_evidence")
        if self.select is not None:
            result = self.select(label, votes)
        if result["status"] == "prepared":
            result.update(version=issue["version"], label=list(label), history_revision=revision)
        return result

    def explain(self, decision: dict, viewer: str = "manager") -> dict:
        """Render a decision with fresh access checks, including losing votes."""
        report = {"status": decision["status"], "reason": decision["reason"]}
        if decision["status"] in {"assigned", "prepared"}:
            if viewer == "manager" and all(
                self.source.reference_visible(card, log, viewer)
                for card, log, _ in decision["sources"]
            ):
                by_employee = defaultdict(list)
                for card, log, who in decision["sources"]:
                    by_employee[who].append([card, log])
                report.update(candidate=decision["candidate"], label=decision["label"],
                              counts=dict(decision["counts"]),
                              evidence=[list(ref) for ref in decision["evidence"]],
                              sources_by_employee=dict(by_employee))
            else:
                report["reason"] = "evidence_restricted"
        return report


class Dispatcher:
    def __init__(self, router: Router, store: DecisionStore, writer: JiraWriter):
        self.router, self.store, self.writer = router, store, writer

    def _reconcile(self, key: str, decision: dict) -> dict:
        try:
            receipt = self.writer.operation(decision["operation_id"])
        except OSError:
            receipt = None
        if (receipt and receipt["key"] == key and receipt["employee"] == decision["candidate"]
                and receipt["status"] in {"assigned", "conflict", "denied"}):
            return self._finish(key, decision, receipt["status"])
        return {"status": "unknown", "reason": "awaiting_operation_receipt"}

    def _finish(self, key, decision, status):
        result = dict(decision, status=status)
        if status != "assigned":
            result["reason"] = "changed_or_unauthorized"
        self.store.finish(key, result)
        return self._report(key, result)

    def _report(self, key, decision):
        if decision["status"] == "assigned":
            current = self.router.source.issue(key)
            if (current["version"] != decision["version"] + 1
                    or current["assignee"] != decision["candidate"]):
                return manual("human_override")
        return self.router.explain(decision)

    def handle(self, key: str) -> dict:
        decision = self.store.decision(key)
        if decision is None:
            try:
                proposal = self.router.propose(key)
            except (KeyError, PermissionError):
                return manual("unavailable_issue")
            except OSError:
                return manual("reader_unavailable")
            if proposal["status"] == "prepared":
                proposal["operation_id"] = uuid4().hex
            decision = self.store.reserve(key, proposal)
        if decision["status"] == "prepared" and self.store.claim(key):
            try:
                status = self.writer.assign(key, decision["candidate"], decision["version"],
                                            decision["operation_id"], decision["evidence"])
            except OSError:
                return self._reconcile(key, decision)
            if status in {"assigned", "conflict", "denied"}:
                return self._finish(key, decision, status)
            return self._reconcile(key, decision)
        if decision["status"] in {"sending", "prepared"}:
            return self._reconcile(key, decision)
        return self._report(key, decision)
