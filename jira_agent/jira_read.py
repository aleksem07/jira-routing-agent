"""Bounded Jira Data Center reads and conditional assignment servlet requests."""

from __future__ import annotations

import http.client
import json
import re
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from queue import Empty, Queue
from threading import Thread
from time import monotonic
from urllib.parse import urlencode, urlsplit


ISSUE_KEY = re.compile(r"[A-Z][A-Z0-9_]{0,31}-[1-9][0-9]{0,15}", re.ASCII)
TOKEN = re.compile(r"[A-Za-z0-9._~+/-]{1,2048}={0,4}", re.ASCII)
MAX_REPLY = 256 * 1024
WRITE_PERMISSIONS = (
    "CREATE_ISSUES", "ASSIGN_ISSUES", "EDIT_ISSUES", "DELETE_ISSUES",
    "TRANSITION_ISSUES", "ADD_COMMENTS", "WORK_ON_ISSUES",
)


class JiraError(Exception):
    pass


class JiraUnavailable(JiraError):
    pass


class JiraAccessDenied(JiraError):
    pass


class DeadlineExceeded(JiraError):
    pass


class DeadlineRunner:
    """Bound a caller's wait and keep the transport slot while an expired call unwinds."""

    def __init__(self, name):
        self.name = name
        self.thread = None

    def run(self, budget, call, *, busy):
        budget.check()
        if self.thread is not None and self.thread.is_alive():
            raise busy
        result = Queue(maxsize=1)

        def request():
            try:
                value = call()
            except Exception as error:
                value = error
            result.put(value)

        self.thread = Thread(target=request, name=self.name, daemon=True)
        self.thread.start()
        try:
            value = result.get(timeout=budget.check())
        except Empty:
            raise DeadlineExceeded from None
        self.thread.join(timeout=budget.check())
        budget.check()
        if isinstance(value, Exception):
            raise value
        return value


class Budget:
    def __init__(self, deadline, max_requests, runner=None):
        self.deadline = deadline
        self.remaining = max_requests
        self.runner = runner

    def check(self):
        seconds = self.deadline - monotonic()
        if seconds <= 0:
            raise DeadlineExceeded
        return seconds

    def take(self):
        seconds = self.require(1)
        self.remaining -= 1
        return min(3.0, seconds)

    def require(self, requests):
        seconds = self.check()
        if self.remaining < requests:
            raise DeadlineExceeded
        return seconds


def timestamp(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:?\d{2})", value
    ):
        raise ValueError("Invalid timestamp")
    value = value.replace("Z", "+00:00")
    if value[-3] != ":":
        value = value[:-2] + ":" + value[-2:]
    try:
        return datetime.fromisoformat(value).astimezone(timezone.utc)
    except OverflowError:
        raise ValueError("Invalid timestamp") from None


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def parse_json(raw):
    return json.loads(raw, object_pairs_hook=_object)


@dataclass(frozen=True)
class Issue:
    key: str
    id: str
    project: str
    issue_type: str
    status_id: str
    created: datetime
    updated: datetime
    # This request-scoped object stays within the decision path.
    text: str
    unassigned: bool
    completion: str | None


class JiraReader:
    def __init__(self, base_url, completion_field):
        endpoint = urlsplit(base_url)
        if (any(not 33 <= ord(char) <= 126 for char in base_url)
                or endpoint.scheme != "https" or not endpoint.hostname or endpoint.username is not None
                or endpoint.query or endpoint.fragment
                or not re.fullmatch(r"(?:/[A-Za-z0-9_-]+)*/?", endpoint.path)
                or not re.fullmatch(r"customfield_[0-9]+", completion_field)):
            raise ValueError("Invalid Jira HTTPS origin or completion field")
        self.host = endpoint.hostname
        self.port = endpoint.port
        self.path = endpoint.path.rstrip("/")
        self.base_url = base_url.rstrip("/")
        self.configured_url = base_url  # Operations written by the scheduler use the configured spelling.
        self.completion_field = completion_field

    def _get(self, resource, token, budget, **parameters):
        path = self.path + "/rest/api/2/" + resource
        if parameters:
            path += "?" + urlencode(parameters)
        return self._request("GET", path, token, budget)

    def assignment_operation(self, token, budget, *, on_dispatch=None, **fields):
        """The only write destination is the conditional assignment servlet."""
        return self._request("POST", self.path + "/plugins/servlet/jira-routing/assignment",
                             token, budget, urlencode(fields, doseq=True), on_dispatch)

    def connection(self, timeout):
        return http.client.HTTPSConnection(self.host, self.port, timeout=timeout)

    def _request(self, method, path, token, budget, body=None, on_dispatch=None):
        if not TOKEN.fullmatch(token):
            raise JiraAccessDenied
        seconds = budget.take()
        if budget.runner is not None:
            return budget.runner.run(
                budget, lambda: self._exchange(method, path, token, budget, body, seconds, on_dispatch),
                busy=JiraUnavailable())
        return self._exchange(method, path, token, budget, body, seconds, on_dispatch)

    def _exchange(self, method, path, token, budget, body, seconds, on_dispatch):
        try:
            with closing(self.connection(seconds)) as connection:
                headers = {"Authorization": "Bearer " + token, "Accept": "application/json",
                           "Cache-Control": "no-cache, no-store"}
                if body is None:
                    connection.request(method, path, headers=headers)
                else:
                    if budget.runner is not None:
                        connection.connect()
                    # Mark conservatively before the deadline check so the caller can tell
                    # that a request could have been sent when it stops waiting.
                    if on_dispatch is not None:
                        on_dispatch()
                    budget.check()
                    headers.update({"Content-Type": "application/x-www-form-urlencoded",
                                    "X-Routing-Request": "1"})
                    connection.request(method, path, body=body, headers=headers)
                with connection.getresponse() as response:
                    if response.status in {401, 403, 404}:
                        raise JiraAccessDenied
                    if response.status != 200:
                        raise JiraUnavailable
                    raw = response.read(MAX_REPLY + 1)
            budget.check()
            if len(raw) > MAX_REPLY:
                raise JiraUnavailable
            return parse_json(raw)
        except (OSError, ValueError, RecursionError, http.client.HTTPException):
            budget.check()
            raise JiraUnavailable from None

    def _has_group(self, user, group):
        try:
            groups = user["groups"]
            names = groups["items"]
            if (not isinstance(names, list) or type(groups["size"]) is not int
                    or len(names) != groups["size"]
                    or not all(isinstance(item, dict) and isinstance(item.get("name"), str) for item in names)):
                raise JiraUnavailable
            return any(item["name"] == group for item in names)
        except (KeyError, TypeError):
            raise JiraUnavailable from None

    def identity(self, token, budget, *, group=None):
        user = self._get("myself", token, budget, expand="groups")
        if (not isinstance(user, dict) or user.get("active") is not True
                or not isinstance(user.get("key"), str) or not user["key"]):
            raise JiraAccessDenied
        if group is not None and not self._has_group(user, group):
            raise JiraAccessDenied
        return user["key"]

    def read_only(self, project, token, budget):
        result = self._get("mypermissions", token, budget, projectKey=project)
        try:
            permissions = result["permissions"]
            checked = set()
            for name, permission in permissions.items():
                key = permission.get("key", name)
                if key in WRITE_PERMISSIONS:
                    if permission.get("havePermission") is not False:
                        return False
                    checked.add(key)
            return checked == set(WRITE_PERMISSIONS)
        except (AttributeError, KeyError, TypeError):
            raise JiraUnavailable from None

    def can_assign(self, issue_key, token, budget):
        if not ISSUE_KEY.fullmatch(issue_key):
            raise JiraAccessDenied
        result = self._get("mypermissions", token, budget, issueKey=issue_key)
        try:
            return result["permissions"]["ASSIGN_ISSUES"]["havePermission"] is True
        except (KeyError, TypeError):
            raise JiraUnavailable from None

    def issue(self, key, token, budget, *, history=False):
        if not ISSUE_KEY.fullmatch(key):
            raise JiraAccessDenied
        fields = "project,issuetype,status,created,updated,assignee,"
        fields += self.completion_field if history else "description"
        result = self._get("issue/" + key, token, budget, fields=fields)
        try:
            field = result["fields"]
            issue = Issue(
                result["key"], result["id"], field["project"]["key"], field["issuetype"]["id"],
                field["status"]["id"],
                timestamp(field["created"]), timestamp(field["updated"]),
                "" if history or field["description"] is None else field["description"],
                field["assignee"] is None, field[self.completion_field] if history else None,
            )
            if (not isinstance(issue.text, str) or not isinstance(issue.id, str) or not issue.id
                    or issue.updated < issue.created
                    or (issue.completion is not None and not isinstance(issue.completion, str))):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            raise JiraUnavailable from None
        if issue.key != key:
            raise JiraAccessDenied
        return issue

    def eligible(self, key, worker, group, token, budget):
        """Return the Jira login for an eligible user, or None after a verified exclusion."""
        user = self._get("user", token, budget, key=worker, expand="groups")
        if not isinstance(user, dict) or user.get("key") != worker:
            raise JiraUnavailable
        if user.get("active") is False:
            return None
        name = user.get("name")
        if (user.get("active") is not True or not isinstance(name, str)
                or not 1 <= len(name) <= 256 or not name.isprintable()):
            raise JiraUnavailable
        if not self._has_group(user, group):
            return None
        for resource in ("user/assignable/search", "user/viewissue/search"):
            result = self._get(resource, token, budget, issueKey=key, username=name, maxResults=50)
            if not isinstance(result, list) or not all(isinstance(item, dict) for item in result):
                raise JiraUnavailable
            if not any(item.get("key") == worker and item.get("active") is True for item in result):
                if len(result) >= 50:
                    raise JiraUnavailable
                return None
        return name
