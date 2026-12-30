"""Make browsers check an app's files with the server before they reuse them."""

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

APP_FILES_PREFIX = "/app-html/"


class RevalidateAppFiles:
    """Add ``Cache-Control: no-cache`` to the app files Nexus serves.

    Nexus sends them with a ``Last-Modified`` date and no ``Cache-Control``, so a
    browser may reuse a script for days (about a tenth of the file's age) without
    a request. After a deploy, users then keep the old app. ``no-cache`` lets a
    browser store a file but makes it ask first. A response that sets its own
    ``Cache-Control`` keeps it.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith(APP_FILES_PREFIX):
            await self.app(scope, receive, send)
            return

        async def send_with_header(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).setdefault("cache-control", "no-cache")
            await send(message)

        await self.app(scope, receive, send_with_header)
