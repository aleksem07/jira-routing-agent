"""Reproduce the two demonstrations and evaluate the separate synthetic cohort."""
import json
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from .gateway import MockJira
from .model import LocalModel
from .router import Dispatcher, Router


DATA = Path(__file__).with_name("data")


def load_data():
    return json.loads((DATA / "dataset.json").read_text(encoding="utf-8"))


def observe(jira, key):
    return {"assignee": jira.issue(key)["assignee"], "attempts": jira.attempts(key),
            "effects": jira.effects(key)}


def demonstrations(data):
    with TemporaryDirectory(prefix="jira-demo-") as directory:
        db = Path(directory) / "stand.sqlite"
        with closing(MockJira(db, data)) as jira:
            agent = Dispatcher(Router(jira, LocalModel()), jira, jira)
            normal = agent.handle("DEMO-001")
            assigned = dict(decision=normal, **observe(jira, "DEMO-001"))
            manual = agent.handle("DEMO-002")
            before_human = observe(jira, "DEMO-002")
            jira.manual_assign("DEMO-002", "ilya")
        with closing(MockJira(db, data)) as jira:
            after_restart = Dispatcher(Router(jira, LocalModel()), jira, jira).handle("DEMO-002")
            after_human = observe(jira, "DEMO-002")
    passed = (
        assigned["assignee"] == "anna" and assigned["attempts"] == 1
        and normal.get("counts") == {"anna": 3, "ilya": 1}
        and len(normal.get("evidence", [])) == 3
        and manual == {"status": "manual", "reason": "history_incomplete"}
        and before_human == {"assignee": None, "attempts": 0, "effects": []}
        and after_restart == manual
        and after_human == {"assignee": "ilya", "attempts": 0,
                            "effects": [{"actor": "human", "employee": "ilya"}]}
    )
    return {"passed": passed, "DEMO-001": assigned,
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
