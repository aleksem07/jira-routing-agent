"""Local Hermes commands for an operator's Jira Data Center session."""

import json
import os
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from uuid import UUID

from .assign import AssignmentWorker
from .atlassian_mcp import connect_atlassian
from .jira_read import Budget, DeadlineRunner, ISSUE_KEY, JiraAccessDenied, JiraReader, TOKEN
from .journal import JournalQueue, prepare_journal
from .llm import AssignmentModel
from .pilot import Pilot, Settings, Snapshot


LOCAL_PLATFORMS = {"cli", "tui", "desktop"}
REVIEW_OUTCOMES = ("assigned", "not_applied", "human_override")


class ResolutionError(ValueError):
    """The operation could not be closed after manual review."""


class QueueBusy(Exception):
    """Another Hermes command is using this journal."""


@contextmanager
def locked_database(state_path, *, create):
    import fcntl

    path = Path(state_path)
    if not path.is_absolute():
        raise ValueError("An absolute persistent state path is required")
    path = path.resolve()
    with path.with_name(path.name + ".hermes.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise QueueBusy from None
        if create:
            path.touch(mode=0o600, exist_ok=True)
        with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)) as database:
            yield database


def operator(reader, settings, token, budget):
    if not TOKEN.fullmatch(token):
        raise JiraAccessDenied
    actor = reader.identity(token, budget, group=settings.operator_group)
    if actor == settings.reader_key:
        raise JiraAccessDenied
    return actor


def rest_budget(settings):
    return Budget(monotonic() + settings.deadline, settings.max_requests, DeadlineRunner("hermes-jira-rest"))


async def route_queue(environment):
    settings = Settings.from_environment(environment)
    if settings.mode() != "auto":
        return {"status": "off"}
    from anyio import to_thread

    token = environment["JIRA_HERMES_PAT"]
    reader = JiraReader(settings.base_url, settings.completion_field)
    pilot = Pilot(settings, Snapshot.load(settings), reader)
    model = AssignmentModel.from_environment()
    actor = await to_thread.run_sync(lambda: operator(reader, settings, token, rest_budget(settings)))

    def run(mcp):
        with locked_database(environment["JIRA_ASSIGN_STATE_DB"], create=True) as database:
            return AssignmentWorker(pilot, model, token, database, mcp=mcp).once()

    async with connect_atlassian(environment["JIRA_HERMES_MCP_URL"], reader.base_url, token, actor,
                                 settings.deadline, environment.get("JIRA_HERMES_MCP_CA_FILE") or None) as mcp:
        return await to_thread.run_sync(run, mcp)


def review_mcp_operation(settings, reader, database, token, owner, operation, outcome, reason):
    if settings.mode() != "off":
        raise ResolutionError("Переключите очередь в off перед сверкой.")
    if (str(UUID(operation)) != operation or outcome not in REVIEW_OUTCOMES
            or not 1 <= len(reason) <= 500 or not reason.isprintable()):
        raise ResolutionError("Укажите UUID, исход сверки и однострочную ссылку на её запись.")
    budget = rest_budget(settings)
    actor = operator(reader, settings, token, budget)
    if actor != owner:
        raise JiraAccessDenied
    queue = JournalQueue(database, settings.base_url, settings.project)
    prepare_journal(database)
    row = database.execute(f"""
        SELECT operations.scope, operations.issue, operations.candidate
        FROM operations JOIN mcp_assignments USING (scope, op)
        WHERE operations.{queue.matches} AND operations.op=? AND operations.state='pending'
        """, (*queue.aliases, operation)).fetchone()
    if row is None:
        raise ResolutionError("Ожидающая операция MCP в этой очереди не найдена.")
    scope, key, candidate = row
    if not ISSUE_KEY.fullmatch(key) or not key.startswith(settings.project + "-"):
        raise JiraAccessDenied
    observed = reader._get("issue/" + key, token, budget, fields="project,issuetype,assignee")
    fields = observed["fields"]
    if (observed["key"] != key or fields["project"]["key"] != settings.project
            or fields["issuetype"]["id"] != settings.issue_type):
        raise JiraAccessDenied
    assignee = fields["assignee"]
    if assignee is not None and (not isinstance(assignee, dict)
                                 or not isinstance(assignee.get("key"), str) or not assignee["key"]):
        raise JiraAccessDenied
    observed_key = assignee["key"] if assignee else None
    if ((outcome == "assigned" and observed_key != candidate)
            or (outcome == "not_applied" and observed_key is not None)
            or (outcome == "human_override" and observed_key == candidate)):
        raise ResolutionError("Текущий исполнитель Jira расходится с исходом сверки.")
    if settings.mode() != "off":
        raise ResolutionError("Режим очереди изменился во время сверки.")
    with database:
        changed = database.execute("UPDATE operations SET state=? WHERE scope=? AND issue=? AND op=? "
                                   "AND state='pending'", (outcome, scope, key, operation)).rowcount
        if changed != 1:
            raise ResolutionError("Операция изменилась во время сверки.")
        database.execute("INSERT INTO manual_resolutions VALUES(?,?,?,?,?,?,?)",
                         (scope, operation, key, actor, outcome, reason, datetime.now(timezone.utc).isoformat()))
    return {"status": outcome, "issue": key, "operation": operation, "reviewed": True}


def review_queue(environment, operation, outcome, reason):
    settings = Settings.from_environment(environment)
    reader = JiraReader(settings.base_url, settings.completion_field)
    with locked_database(environment["JIRA_ASSIGN_STATE_DB"], create=False) as database:
        return review_mcp_operation(settings, reader, database, environment["JIRA_HERMES_PAT"],
                                    environment["JIRA_HERMES_QUEUE_OWNER_KEY"], operation, outcome, reason)


def register(ctx):
    async def route(raw_args, *, platform=""):
        if platform not in LOCAL_PLATFORMS:
            return "Команда доступна в локальной сессии Hermes."
        if raw_args.strip():
            return "Используйте /jira-route без аргументов."
        try:
            return json.dumps(await route_queue(os.environ), ensure_ascii=False)
        except QueueBusy:
            return "Другой проход или сверка очереди ещё выполняется."
        except Exception:
            # Keep SDK errors, remote Jira response bodies and credentials out of Hermes transcripts.
            return "Проход Jira прерван. Проверьте конфигурацию, права, доступность jira_assign_issue и журнал операций."

    async def resolve(raw_args, *, platform=""):
        if platform not in LOCAL_PLATFORMS:
            return "Команда доступна в локальной сессии Hermes."
        parts = raw_args.split(maxsplit=2)
        if len(parts) != 3:
            return "Используйте /jira-route-resolve <UUID> <assigned|not_applied|human_override> <ссылка на сверку>."
        try:
            from anyio import to_thread

            return json.dumps(await to_thread.run_sync(review_queue, os.environ, *parts), ensure_ascii=False)
        except QueueBusy:
            return "Другой проход или сверка очереди ещё выполняется."
        except ResolutionError as error:
            return str(error)
        except Exception:
            return "Сверка Jira не завершена. Проверьте UUID, роль владельца и журнал операций."

    ctx.register_command("jira-route", handler=route, description="Обработать одну страницу очереди Jira")
    ctx.register_command("jira-route-resolve", handler=resolve, description="Закрыть операцию Jira после сверки")
