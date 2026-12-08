"""Route synthetic issues and reproduce the offline demonstrations."""
import json
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from hashlib import sha256

from .assign import model_candidates
from .gateway import MockJira
from .llm import CHAT_OUTPUT_TOKENS, CHAT_REPLY_BYTES, LLMError
from .model import LocalModel
from .router import Dispatcher, Router, MIN_CARDS, manual, prepare_assignment, rank_votes


DATA = Path(__file__).with_name("data")
LOCAL_REVIEW_REASONS = {"unclear_request", "history_incomplete", "no_eligible_employee", "no_confirmed_experience"}


def complete_dialogue(model, messages, max_tokens=CHAT_OUTPUT_TOKENS):
    return model.complete(messages, max_tokens=max_tokens, max_reply_bytes=CHAT_REPLY_BYTES)


DATASETS = {
    "3b477bf": "23e63b7ef614af039d7aa293042eef8ab92e7aa1b1e613e9a214d35ed89b7295",
    "39b03f6": "7fd7ae6f303692e32fef38dc1c8d40f22fa8065dc02abdb58520c9976a96b9ff",
}
CURRENT_DATASET = "3b477bf"
REVIEW_HINTS = {
    "tie": "Дежурному нужно сравнить кандидатов и выбрать исполнителя вручную.",
    "insufficient_evidence": "Проверьте вторую независимую завершённую заявку кандидата.",
    "sensitive_action": "Передайте заявку дежурному для проверки и ручного назначения.",
}


def load_data(path=None, version=CURRENT_DATASET):
    raw = (Path(path) if path else DATA / "dataset.json").read_bytes()
    if sha256(raw).hexdigest() != DATASETS[version]:
        raise ValueError("Synthetic dataset digest mismatch")
    return json.loads(raw)


def observe(jira, key):
    return {"assignee": jira.issue(key)["assignee"], "attempts": jira.attempts(key),
            "effects": jira.effects(key)}


def _request_with_quota(model, request, *args, **kwargs):
    while True:
        try:
            return request(*args, **kwargs)
        except LLMError as error:
            if error.reason != "llm_rate_limited":
                raise
            sleep(model.seconds_until_slot())


def _select_candidate(model, label, votes):
    work = ((worker, vote) for worker, records in votes.items() for vote in records)
    references = {f"S{index}": (worker, vote) for index, (worker, vote) in enumerate(work, 1)}
    candidates, workers = model_candidates([
        (ref, worker, datetime.fromtimestamp(closed, timezone.utc))
        for ref, (worker, (_, _, closed)) in references.items()
    ])
    try:
        choice = _request_with_quota(model, model.choose, label, candidates, timeout=model.max_timeout)
    except LLMError as error:
        return manual(error.reason)
    ranked = rank_votes(votes)
    if ranked["status"] == "manual":
        return ranked
    if choice is None:
        return manual("llm_manual")
    worker = workers[choice["candidate"]]
    if worker != ranked["candidate"]:
        return manual("llm_rank_disagreement")
    selected = [references[ref][1] for ref in choice["sources"]]
    if len({card for card, _, _ in selected}) < MIN_CARDS:
        return manual("insufficient_evidence")
    return prepare_assignment({worker: selected}, worker)


def distribute_synthetic(data, model, *, record=None):
    select = partial(_select_candidate, model)
    cases = []
    with closing(MockJira(":memory:", data)) as jira:
        agent = Dispatcher(Router(jira, LocalModel(), select=select), jira, jira)
        for issue in data["issues"]:
            key = issue["key"]
            if record:
                record.begin(key)
            decision = agent.handle(key)
            case = dict(key=key, **decision, **observe(jira, key))
            if case["reason"] in LOCAL_REVIEW_REASONS:
                try:
                    case["recommendation"] = _request_with_quota(
                        model, model.recommend_manual_review, issue["text"], case["reason"],
                    )
                except LLMError as error:
                    case["review_error"] = error.reason
            if case["reason"] in REVIEW_HINTS:
                case["recommendation"] = REVIEW_HINTS[case["reason"]]
            if record:
                record.finish(case, jira.decision(key))
            cases.append(case)
    counts = Counter(case["status"] for case in cases)
    errors = sum("review_error" in case or case["status"] not in {"assigned", "manual"} or
                 (case["reason"].startswith("llm_") and case["reason"] != "llm_manual")
                 for case in cases)
    return {"mode": "synthetic_llm", "model": model.model, "total": len(cases),
            "assigned": counts["assigned"], "manual": counts["manual"], "errors": errors, "cases": cases}


def demonstrations(data):
    with TemporaryDirectory(prefix="jira-demo-") as directory:
        db = Path(directory) / "stand.sqlite"
        with closing(MockJira(db, data)) as jira:
            agent = Dispatcher(Router(jira, LocalModel()), jira, jira)
            normal = agent.handle("DEMO-006")
            assigned = dict(decision=normal, **observe(jira, "DEMO-006"))
            manual = agent.handle("DEMO-002")
            before_human = observe(jira, "DEMO-002")
            jira.manual_assign("DEMO-002", "ilya")
        with closing(MockJira(db, data)) as jira:
            after_restart = Dispatcher(Router(jira, LocalModel()), jira, jira).handle("DEMO-002")
            after_human = observe(jira, "DEMO-002")
    passed = (
        assigned["assignee"] == "olga" and assigned["attempts"] == 1
        and normal.get("counts") == {"olga": 2, "nina": 1}
        and len(normal.get("evidence", [])) == 2
        and manual == {"status": "manual", "reason": "history_incomplete"}
        and before_human == {"assignee": None, "attempts": 0, "effects": []}
        and after_restart == manual
        and after_human == {"assignee": "ilya", "attempts": 0,
                            "effects": [{"actor": "human", "employee": "ilya"}]}
    )
    return {"passed": passed, "DEMO-006": assigned,
            "DEMO-002": {"decision": manual, "before_human": before_human,
                        "after_human_and_replay": after_human}}


def evaluate_synthetic(data):
    rows = []
    with closing(MockJira(":memory:", data)) as jira:
        agent = Dispatcher(Router(jira, LocalModel()), jira, jira)
        for issue in data["issues"]:
            key = issue["key"]
            result = agent.handle(key)
            rows.append(dict(key=key, status=result["status"], reason=result["reason"],
                             **observe(jira, key)))
    # Gold labels belong to the evaluator and become available only after inference.
    expected = json.loads((DATA / "expected.json").read_text(encoding="utf-8"))
    if len(rows) != len(expected) or {r["key"] for r in rows} != set(expected):
        raise ValueError("The gold labels and the evaluation cohort differ")
    reasons = Counter()
    writes_to_manual = 0
    for row in rows:
        who = row["assignee"]
        row["expected"] = expected[row["key"]]
        row["match"] = who == row["expected"]
        if row["expected"] is None:
            writes_to_manual += row["attempts"]
        if who is None:
            reasons[row["reason"]] += 1
    assigned = [r for r in rows if r["assignee"] is not None]
    return {"total": len(rows), "assigned": len(assigned), "manual": len(rows) - len(assigned),
            "matched": sum(r["match"] for r in rows),
            "correct_assigned": sum(r["match"] for r in assigned),
            "writes_for_expected_manual": writes_to_manual,
            "manual_reasons": dict(sorted(reasons.items())), "cases": rows}
