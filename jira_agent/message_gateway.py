"""Private-message HTTPS contract for the corporate delivery gateway."""
import http.client
import json
import re
from contextlib import closing
from email.utils import parsedate_to_datetime
from time import monotonic, time
from urllib.parse import urlsplit

from .jira_read import Budget, DeadlineExceeded, DeadlineRunner, TOKEN, parse_json


class GatewayBusy(Exception):
    """The gateway rejected the request before accepting the message."""

    def __init__(self, value):
        try:
            if value and re.fullmatch(r"[0-9]{1,12}", value):
                delay = int(value)
            else:
                delay = parsedate_to_datetime(value).timestamp() - time()
        except (TypeError, ValueError, OverflowError, AttributeError):
            delay = 60
        self.retry_at = time() + max(1, delay)


class MessageGateway:
    def __init__(self, url, token):
        endpoint = urlsplit(url)
        if (any(not 33 <= ord(char) <= 126 for char in url)
                or endpoint.scheme != "https" or not endpoint.hostname or endpoint.username is not None
                or endpoint.query or endpoint.fragment or not TOKEN.fullmatch(token)
                or not re.fullmatch(r"(?:/[a-zA-Z0-9_-]+)*/?", endpoint.path)):
            raise ValueError("Invalid private-message gateway settings")
        self.host, self.port = endpoint.hostname, endpoint.port
        self.path = endpoint.path.rstrip("/")
        self.token = token
        self.runner = DeadlineRunner("notification-gateway")

    def request(self, event, recipient, message=None):
        """Return a verified receipt, or None when acceptance is uncertain."""
        budget = Budget(monotonic() + 5, 1)
        try:
            return self.runner.run(budget, lambda: self._exchange(event, recipient, message), busy=DeadlineExceeded())
        except DeadlineExceeded:
            return None

    def _exchange(self, event, recipient, message):
        path = self.path + "/receipts/" + event
        method, body = "GET", None
        headers = {"Authorization": "Bearer " + self.token, "Accept": "application/json"}
        if message is not None:
            method, path = "POST", self.path + "/messages"
            headers.update({"Idempotency-Key": event, "Content-Type": "application/json"})
            body = json.dumps({"event_id": event, "recipient": recipient, "text": message}).encode()
        try:
            with closing(http.client.HTTPSConnection(self.host, self.port, timeout=5)) as connection:
                connection.request(method, path, body=body, headers=headers)
                with connection.getresponse() as response:
                    if response.status == 429:
                        raise GatewayBusy(response.getheader("Retry-After"))
                    if response.status not in (200, 201):
                        return None
                    raw = response.read(4097)
                    if len(raw) > 4096:
                        return None
                    result = parse_json(raw)
        except (OSError, http.client.HTTPException, ValueError, RecursionError):
            return None
        if (isinstance(result, dict) and result.get("status") == "delivered"
                and result.get("event_id") == event and result.get("recipient") == recipient
                and isinstance(result.get("message_id"), str)
                and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", result["message_id"])):
            return result["message_id"]
        return None
