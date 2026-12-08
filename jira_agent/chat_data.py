"""Read-only views of Jira issues and the scheduler's decision journal."""

import re
from collections import defaultdict
from time import monotonic
from unicodedata import category

from .jira_read import Budget, DeadlineExceeded, ISSUE_KEY, JiraAccessDenied, JiraUnavailable, parse_json, timestamp
from .journal import JournalQueue, issue_version
from .pilot import Completion


def display(user):
    return plain(user.get("displayName") or user.get("name") or user["key"])


def plain(value):
    return " ".join("".join(c if category(c)[0] != "C" else " " for c in value).split())


REASONS = {
    "sensitive_action": "операция требует решения дежурного",
    "insufficient_evidence": "требуются две независимые завершённые заявки",
    "unclear_request": "неясны действие или система",
    "no_eligible_employee": "нет подходящего исполнителя",
    "tie": "у кандидатов равные основания",
    "llm_manual": "модель передала выбор дежурному",
    "history_incomplete": "история работ неполна",
    "no_confirmed_experience": "нет подтверждённого опыта",
    "evidence_restricted": "основание недоступно",
    "llm_unavailable": "шлюз модели недоступен",
    "llm_invalid_response": "ответ модели не прошёл проверку",
    "llm_output_truncated": "ответ модели оборвался по лимиту токенов",
    "jira_unavailable": "не удалось проверить данные Jira",
    "issue_changed": "заявка или основания изменились",
}


class ChatData:
    def __init__(self, reader, token, project, approvals, db=None):
        if not ISSUE_KEY.fullmatch(project + "-1"):
            raise ValueError("Invalid project")
        self.reader = reader
        self.token = token
        self.project = project
        self.approvals = {item.strip() for item in approvals.split(",") if item.strip()}
        if any(not re.fullmatch(r"[0-9]+", item) for item in self.approvals):
            raise ValueError("Invalid approval status")
        self.db = db
        self.queue = JournalQueue(db, reader.base_url, project)
        self.scope = self.queue.key

    def tables(self):
        if self.db is None:
            return set()
        return {name for name, in self.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    def link(self, key):
        return f"{key} ({self.reader.base_url}/browse/{key})"

    def valid_key(self, key):
        return isinstance(key, str) and ISSUE_KEY.fullmatch(key) and key.startswith(self.project + "-")

    def get(self, path, budget, **params):
        return self.reader._get(path, self.token, budget, **params)

    def check_issue(self, row):
        if not self.valid_key(row["key"]) or row["fields"]["project"]["key"] != self.project:
            raise JiraAccessDenied
        return row

    def search(self, unfinished):
        jql = f'project = "{self.project}"'
        if unfinished:
            jql += ' AND statusCategory != Done'
        budget = Budget(monotonic() + 30, 128)
        start = 0
        total = None
        rows = {}
        complete = True
        while True:
            try:
                page = self.get("search", budget, jql=jql + " ORDER BY key ASC", startAt=start,
                                maxResults=50, fields="project,assignee,status,updated")
            except (DeadlineExceeded, JiraUnavailable):
                if not rows:
                    raise
                return list(rows.values()), False
            if page["startAt"] != start or not isinstance(page["issues"], list):
                raise JiraUnavailable
            if total is not None and total != page["total"]:
                complete = False
            total = page["total"]
            for row in page["issues"]:
                self.check_issue(row)
                if row["key"] in rows:
                    complete = False
                rows[row["key"]] = row
            start += len(page["issues"])
            if start >= total or not page["issues"]:
                return list(rows.values()), complete and len(rows) == total

    def waiting(self, rows):
        groups = defaultdict(list)
        tables = self.tables()
        for row in rows:
            key, fields = row["key"], row["fields"]
            version = issue_version(timestamp(fields["updated"]))
            approval = fields["status"]["id"] in self.approvals
            manual = None
            if fields["assignee"] is None and "manual_reviews" in tables:
                manual = self.db.execute(
                    f"SELECT reason FROM manual_reviews WHERE {self.queue.matches} AND issue=? AND version=? "
                    "ORDER BY scope=? DESC LIMIT 1", (*self.queue.aliases, key, version, self.scope)).fetchone()
            if manual:
                groups["review"].append((key, REASONS.get(manual[0], manual[0])))
            if approval:
                suffix = " (также на ручном разборе)" if manual else ""
                groups["approval"].append((key, plain(fields["status"]["name"]) + suffix))
            if "operations" in tables and self.db.execute(
                    f"SELECT 1 FROM operations WHERE {self.queue.matches} AND issue=? AND state='pending' LIMIT 1",
                    (*self.queue.aliases, key)).fetchone():
                groups["receipt"].append((key, "итог записи пока неизвестен"))
        unavailable = {}
        if not self.approvals:
            unavailable["approval"] = "Статусы согласования Jira не настроены."
        if "manual_reviews" not in tables:
            unavailable["review"] = "Для этого списка нет данных журнала."
        if "operations" not in tables:
            unavailable["receipt"] = "Для этого списка нет данных журнала."
        return groups, unavailable

    def detail(self, key):
        if not self.valid_key(key):
            raise JiraAccessDenied
        budget = Budget(monotonic() + 30, 128)
        row = self.check_issue(self.get("issue/" + key, budget, fields="project,assignee,status,updated",
                                        expand="changelog"))
        if row["key"] != key:
            raise JiraAccessDenied
        user = row["fields"]["assignee"]
        facts = [self.link(key), "Текущий исполнитель — " + (display(user) if user else "не назначен") + "."]
        if not user:
            return facts, None
        log = row.get("changelog") or {}
        histories = log.get("histories", [])
        if log.get("startAt") != 0 or log.get("total") != len(histories):
            return facts + ["История назначения доступна не полностью. Основание не установлено."], user["key"]
        events = []
        for history in histories:
            for item in history["items"]:
                if item.get("fieldId") == "assignee" or item.get("field") == "assignee":
                    events.append((timestamp(history["created"]), history, item))
        events.sort(key=lambda event: event[0])
        if not events:
            return facts + ["В доступной истории нет записи о причине назначения."], user["key"]
        when, event, change = events[-1]
        if (len(events) > 1 and events[-2][0] == when
                or change.get("to") not in {user["key"], user.get("name") or user["key"]}):
            return facts + ["Не удалось однозначно связать историю с текущим назначением."], user["key"]
        author = event.get("author") or {}
        facts.append(f"Изменение поля исполнителя: {display(author) if author else 'автор неизвестен'}, "
                     f"{event['created']}.")
        if change.get("from") is None:
            op = self.current_operation(key, user["key"], events)
            if op is not None:
                facts.append("Назначение подтверждено журналом агента.")
                visible = self.visible_sources(op, user["key"], budget)
                return facts + (visible or ["Подтверждённые основания не записаны или недоступны."]), user["key"]
        metadata = event.get("historyMetadata") or {}
        extra = metadata.get("extraData") or {}
        reason = extra.get("assignmentReason")
        if not reason and len(event["items"]) == 1:
            reason = extra.get("reason") or (metadata.get("cause") or {}).get("displayName")
        facts.append("Записанная причина: " + plain(reason) if isinstance(reason, str) and reason.strip()
                     else "Причина этого назначения в доступной истории не записана.")
        return facts, user["key"]

    def current_operation(self, key, candidate, events):
        if "operations" not in self.tables():
            return None
        row = self.db.execute(
            f"SELECT version,op FROM operations WHERE {self.queue.matches} AND issue=? AND candidate=? "
            "AND state='assigned' ORDER BY CAST(version AS INTEGER) DESC LIMIT 1",
            (*self.queue.aliases, key, candidate)).fetchone()
        if row:
            # The conditional write started from an unassigned version. Even a subsequent
            # assignment back to the same person invalidates that decision's explanation.
            version, operation = row
            changes = sum(int(issue_version(t)) >= int(version) for t, _, _ in events)
            if changes == 1:
                return operation
        return None

    def visible_sources(self, op, candidate, budget):
        if "decision_sources" not in self.tables():
            return []
        verified = []
        rows = self.db.execute("SELECT issue,source_id,updated,label FROM decision_sources "
                               f"WHERE {self.queue.matches} AND op=? ORDER BY issue", (*self.queue.aliases, op))
        for key, ident, updated, label in rows:
            if not self.valid_key(key):
                continue
            try:
                source = self.reader.issue(key, self.token, budget, history=True)
            except JiraAccessDenied:
                continue
            if (source.id != ident or source.project != self.project or not source.completion
                    or source.updated != timestamp(updated)):
                continue
            record = Completion.parse(parse_json(source.completion))
            if record.worker == candidate and " / ".join(record.label) == label:
                verified.append(f"Подтверждённая работа {self.link(key)} — {label}.")
        return verified
