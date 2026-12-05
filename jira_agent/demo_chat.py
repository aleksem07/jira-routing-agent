"""Read-only chat view of the same synthetic queue used by the CLI demonstration."""

from collections import defaultdict
from contextlib import closing

from .chat_data import REASONS
from .demo import load_data
from .gateway import MockJira
from .jira_read import JiraAccessDenied
from .model import LocalModel
from .router import Dispatcher, Router


class DemoChatData:
    def __init__(self):
        data = load_data()
        self.people = {p["id"]: p["name"] for p in data["people"]}
        self.issues = {}
        self.decisions = {}
        self.rows = []
        with closing(MockJira(":memory:", data)) as jira:
            dispatcher = Dispatcher(Router(jira, LocalModel()), jira, jira)
            for issue in data["issues"]:
                key = issue["key"]
                self.issues[key] = issue
                self.decisions[key] = dispatcher.handle(key)
                uid = jira.issue(key)["assignee"]
                user = {"key": uid, "displayName": self.people[uid]} if uid else None
                self.rows.append({"key": key, "fields": {"assignee": user}})

    def valid_key(self, key):
        return isinstance(key, str) and key in self.issues

    def link(self, key):
        return key

    def search(self, unfinished):
        # All incoming issues in this fixture are open; completed work supplies evidence.
        return self.rows, True

    def detail(self, key):
        if not self.valid_key(key):
            raise JiraAccessDenied
        issue = self.issues[key]
        decision = self.decisions[key]
        facts = [key, issue["text"]]
        if decision["status"] == "assigned":
            uid = decision["candidate"]
            facts.append(f"Текущий исполнитель — {self.people[uid]}.")
            for source, work in decision["evidence"]:
                facts.append(f"Подтверждённая работа {source}, запись {work}.")
            return facts, uid
        facts.append("Исполнитель не назначен. " + self.reason(decision))
        return facts, None

    @staticmethod
    def reason(decision):
        return REASONS.get(decision["reason"], decision["reason"])

    def waiting(self, rows):
        groups = defaultdict(list)
        for row in rows:
            key = row["key"]
            decision = self.decisions[key]
            if decision["status"] == "manual":
                groups["review"].append((key, self.reason(decision)))
            if self.issues[key].get("awaiting_approval"):
                label = "На согласовании"
                if decision["status"] == "manual":
                    label += " (также на ручном разборе)"
                groups["approval"].append((key, label))
            if decision["status"] == "unknown":
                groups["receipt"].append((key, "итог записи пока неизвестен"))
        return groups, {}
