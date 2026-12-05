"""Use the corporate Streamable HTTP MCP for one write capability."""

import json
import ssl
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from .jira_read import JiraUnavailable, MAX_REPLY, TOKEN, parse_json


ASSIGN_TOOL = "jira_assign_issue"


class AtlassianAssignment:
    def __init__(self, session, actor, from_thread, fail_after):
        self.session = session
        self.actor = actor
        self.from_thread = from_thread
        self.fail_after = fail_after

    def assign(self, issue_key, login, budget, *, on_dispatch):
        timeout = budget.take()
        budget.check()
        on_dispatch()
        self.from_thread(self._assign, issue_key, login, timeout)

    async def _assign(self, issue_key, login, timeout):
        try:
            with self.fail_after(timeout):
                result = await self.session.call_tool(ASSIGN_TOOL, {
                    "issue_key": issue_key,
                    "assignee": json.dumps({"name": login}),
                })
            if result.isError or len(result.content) != 1:
                raise JiraUnavailable
            content = result.content[0]
            if content.type != "text" or len(content.text) > MAX_REPLY:
                raise JiraUnavailable
            if parse_json(content.text)["issue"]["key"] != issue_key:
                raise JiraUnavailable
        except Exception:
            # Server errors can include credentials or issue contents. Once called, the outcome is uncertain.
            raise JiraUnavailable from None


@asynccontextmanager
async def connect_atlassian(url, jira_url, token, actor, timeout, ca_file=None):
    endpoint = urlsplit(url)
    if (endpoint.scheme != "https" or not endpoint.hostname or endpoint.username is not None
            or "?" in url or "#" in url or any(not 33 <= ord(char) <= 126 for char in url)
            or not TOKEN.fullmatch(token)):
        raise ValueError("Invalid corporate MCP configuration")

    from anyio import fail_after, from_thread
    from httpx import AsyncClient, Timeout
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    # The host, Jira origin and credentials come from trusted deployment settings.
    # Never follow a redirect with the personal Jira token.
    headers = {"X-Atlassian-Jira-Personal-Token": token, "X-Atlassian-Jira-Url": jira_url}
    tls = ssl.create_default_context(cafile=ca_file)
    async with AsyncClient(headers=headers, follow_redirects=False, trust_env=False,
                           verify=tls, timeout=Timeout(timeout)) as http:
        async with streamable_http_client(url, http_client=http) as (incoming, outgoing, _):
            async with ClientSession(incoming, outgoing) as session:
                with fail_after(timeout):
                    await session.initialize()
                    cursor = None
                    for _ in range(8):
                        page = await session.list_tools(cursor=cursor)
                        if any(tool.name == ASSIGN_TOOL for tool in page.tools):
                            break
                        cursor = page.nextCursor
                        if cursor is None:
                            raise JiraUnavailable
                    else:
                        raise JiraUnavailable
                yield AtlassianAssignment(session, actor, from_thread.run, fail_after)
