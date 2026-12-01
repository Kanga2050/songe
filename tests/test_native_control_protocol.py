"""Exercise the exact hardware HTTP helper against control and generation responses."""
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux hardware harness")

HTTP_SOURCE = "def call(path,body=None,up=False,timeout=900):\n url=('http://127.0.0.1:8000'if up else'http://127.0.0.1:7613')+path\n req=urllib.request.Request(url,data=json.dumps(body).encode()if body is not None else None,headers={'content-type':'application/json'})\n with urllib.request.urlopen(req,timeout=timeout)as h:\n  raw=h.read()\n  try:return json.loads(raw)\n  except ValueError:return dict(raw=raw.decode(errors='replace'),status=h.status)"


@pytest.fixture
def endpoint():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            bodies = {
                "/load": (200, b"Success: LoRA adapter added", "text/plain"),
                "/unload": (200, b"", "text/plain"),
                "/chat": (200, b'{"choices":[{"message":{"content":"hello"}}]}', "application/json"),
                "/failure": (400, b'{"error":"invalid adapter"}', "application/json"),
            }
            status, data, kind = bodies[self.path]
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        source = HTTP_SOURCE.replace("http://127.0.0.1:8000", url).replace("http://127.0.0.1:7613", url)
        namespace = {"json": json, "urllib": SimpleNamespace(request=urllib.request)}
        exec(compile(source, "staged-http-helper", "exec"), namespace)
        yield namespace["call"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_control_success_does_not_require_json(endpoint):
    assert endpoint("/load", {}, up=True) == {"raw": "Success: LoRA adapter added", "status": 200}
    assert endpoint("/unload", {}, up=True) == {"raw": "", "status": 200}


def test_generation_json_is_preserved(endpoint):
    assert endpoint("/chat", {}, up=False)["choices"][0]["message"]["content"] == "hello"


def test_real_http_errors_are_not_swallowed(endpoint):
    with pytest.raises(urllib.error.HTTPError) as caught:
        endpoint("/failure", {}, up=True)
    assert caught.value.code == 400
