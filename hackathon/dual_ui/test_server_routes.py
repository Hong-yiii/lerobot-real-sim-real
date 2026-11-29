import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import server


def post(port: int, path: str) -> int:
    request = Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps({"type": "gaze", "choice_id": "choice_1", "confidence": 1}).encode(),
        headers={"X-Dual-UI": "1", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=5) as response:
            return response.status
    except HTTPError as error:
        return error.code


def test_there_is_no_route_that_injects_a_band_signal() -> None:
    # INVARIANT: Only a real band WebSocket message produces a signal or a choice.
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        port = httpd.server_address[1]
        assert post(port, "/api/band/simulate") == 404
        assert server.DECISIONS.session is None
    finally:
        httpd.shutdown()
