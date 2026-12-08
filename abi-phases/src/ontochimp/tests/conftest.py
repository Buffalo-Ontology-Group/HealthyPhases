"""Fixtures: a fake OntoChimp on a local HTTP server, and the module's logs.

Model names in the fixtures are neutral (``ModelA``, ``ModelB``, ...): the
code must take the model names from the answer.
"""

import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from naas_abi_core.engine.engine_configuration.EngineConfiguration import GlobalConfig

from ontochimp import OntochimpConfiguration


def configuration(**values) -> OntochimpConfiguration:
    # global_config is what the engine gives every module; it plays no part here.
    return OntochimpConfiguration(
        global_config=GlobalConfig.model_construct(), **values
    )


def answer(project_key: int = 156, *terms: dict) -> dict:
    """An answer of /ontochimp_retrieve_proj with ``terms``."""
    rows = [{"project_key": project_key, **term} for term in terms]
    return {"project_key": project_key, "count": len(rows), "terms": rows}


SIX_TERMS = answer(
    156,
    {"term_norm": "will to live", "ModelA": 1, "ModelB": 0, "ModelC": 1},
    {"term_norm": "solitude", "ModelA": 1, "ModelB": 1, "ModelC": 1},
    {"term_norm": "loneliness", "ModelA": 0, "ModelB": 1, "ModelC": 0},
    {"term_norm": "hope", "ModelA": 1, "ModelB": 0, "ModelC": 0},
    {"term_norm": "meaning in life", "ModelA": 0, "ModelB": 0, "ModelC": 1},
    {"term_norm": "social isolation", "ModelA": 1, "ModelB": 1, "ModelC": 0},
)


@dataclass
class Reply:
    status: int = 200
    body: bytes | dict | list | str = b""
    headers: dict[str, str] = field(default_factory=dict)
    #: Seconds to wait before the answer.
    delay: float = 0.0
    #: Seconds to wait before each byte of the body (0: the body at once).
    trickle: float = 0.0


@dataclass
class Received:
    method: str
    path: str
    headers: dict[str, str]
    body: bytes

    def json(self):
        return json.loads(self.body)


class FakeOntochimp:
    """A local HTTP server. ``handler(request) -> Reply`` gives each answer;
    ``received`` keeps every request."""

    def __init__(self):
        self.received: list[Received] = []
        self.handler: Callable[[Received], Reply] = lambda _r: Reply(body=SIX_TERMS)
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def _serve(self):
                length = int(self.headers.get("Content-Length") or 0)
                request = Received(
                    self.command,
                    self.path,
                    dict(self.headers),
                    self.rfile.read(length),
                )
                fake.received.append(request)
                reply = fake.handler(request)
                if reply.delay:
                    time.sleep(reply.delay)
                body = reply.body
                if not isinstance(body, bytes):
                    body = (
                        body.encode()
                        if isinstance(body, str)
                        else json.dumps(body).encode()
                    )
                try:
                    self.send_response(reply.status)
                    for key, value in reply.headers.items():
                        self.send_header(key, value)
                    self.end_headers()
                    if reply.trickle:
                        self.wfile.flush()
                        for byte in body:
                            time.sleep(reply.trickle)
                            self.wfile.write(bytes([byte]))
                            self.wfile.flush()
                    else:
                        self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the client gave up first

            do_GET = do_POST = _serve

            def log_message(self, *_args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def ontochimp():
    fake = FakeOntochimp()
    yield fake
    fake.close()


@pytest.fixture
def other_host():
    fake = FakeOntochimp()
    yield fake
    fake.close()


@pytest.fixture
def log_messages():
    """Messages logged during a test, tracebacks included."""
    from naas_abi_core import logger

    messages: list[str] = []
    handler = logger.add(lambda message: messages.append(str(message)))
    yield messages
    logger.remove(handler)
