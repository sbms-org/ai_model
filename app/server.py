"""HTTP contract for the ai_model service: GET /health and POST /summarize.

Uses only the Python standard library so the runtime image stays small apart
from PyTorch. Designed for server-to-server calls from the API; no browser CORS
headers are emitted.
"""

from __future__ import annotations

import hmac
import json
import logging
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional
from urllib.parse import urlsplit

from .config import Settings
from .schemas import RequestValidationError, validate_summarize_payload
from .summarizer import ReviewSummarizer

logger = logging.getLogger("ai_model.server")

MAX_BODY_BYTES = 512 * 1024
_UNSET = object()


class SummarizerHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, handler, summarizer: ReviewSummarizer, api_key: str):
        super().__init__(address, handler)
        self.summarizer = summarizer
        self.api_key = api_key
        self.started_at = time.monotonic()


class SummarizerRequestHandler(BaseHTTPRequestHandler):
    server_version = "ServiceBookAI/1.0"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    # -- helpers -----------------------------------------------------------
    def _path(self) -> str:
        return urlsplit(self.path).path.rstrip("/") or "/"

    def _send_json(
        self,
        status: int,
        payload: Dict[str, Any],
        *,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for key, value in (extra_headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _error(
        self,
        status: int,
        code: str,
        message: str,
        *,
        details: Any = None,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        error: Dict[str, Any] = {"code": code, "message": message}
        if details is not None:
            error["details"] = details
        self._send_json(status, {"error": error}, extra_headers=extra_headers)

    def _method_not_allowed(self, allowed: str) -> None:
        self._error(
            405,
            "METHOD_NOT_ALLOWED",
            "Method not allowed",
            extra_headers={"Allow": allowed},
        )

    def _read_api_key(self) -> str:
        authorization = self.headers.get("Authorization", "").strip()
        if authorization:
            parts = authorization.split(" ", 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                return parts[1].strip()
            return ""
        return self.headers.get("X-API-Key", "").strip()

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        logger.info("%s - %s", self.address_string(), fmt % args)

    # -- routes ------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        path = self._path()
        if path == "/health":
            server: SummarizerHTTPServer = self.server  # type: ignore[assignment]
            health = server.summarizer.health()
            health.update(
                {
                    "authConfigured": bool(server.api_key),
                    "uptimeSeconds": round(time.monotonic() - server.started_at, 3),
                }
            )
            self._send_json(200 if health.get("ready") else 503, health, extra_headers={"Cache-Control": "no-store"})
            return
        if path == "/summarize":
            self._method_not_allowed("POST")
            return
        self._error(404, "NOT_FOUND", "Not found")

    def do_POST(self) -> None:  # noqa: N802
        path = self._path()
        if path == "/health":
            self._method_not_allowed("GET")
            return
        if path != "/summarize":
            self._error(404, "NOT_FOUND", "Not found")
            return

        server: SummarizerHTTPServer = self.server  # type: ignore[assignment]
        expected_key = server.api_key
        if not expected_key:
            self._error(
                503,
                "AI_MODEL_AUTH_NOT_CONFIGURED",
                "The service has no AI_MODEL_API_KEY configured",
            )
            return

        provided_key = self._read_api_key()
        if not provided_key or not hmac.compare_digest(
            provided_key.encode("utf-8"), expected_key.encode("utf-8")
        ):
            self._error(
                401,
                "UNAUTHORIZED",
                "Invalid or missing API key",
                extra_headers={"WWW-Authenticate": "Bearer"},
            )
            return

        raw_length = self.headers.get("Content-Length")
        try:
            length = int(raw_length) if raw_length is not None else 0
        except ValueError:
            self._error(400, "INVALID_REQUEST", "Invalid Content-Length")
            return
        if length <= 0:
            self._error(400, "INVALID_JSON", "Request body must be JSON")
            return
        if length > MAX_BODY_BYTES:
            self._error(413, "PAYLOAD_TOO_LARGE", "Request body is too large")
            return

        raw_body = self.rfile.read(length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._error(400, "INVALID_JSON", "Request body must be valid JSON")
            return

        try:
            request = validate_summarize_payload(payload, server.settings)
        except RequestValidationError as exc:
            self._error(exc.status, exc.code, exc.message)
            return

        started = time.perf_counter()
        try:
            result = server.summarizer.summarize(
                request["providerId"],
                request["providerName"],
                request["reviews"],
                max_reviews=request["maxReviews"],
                max_chars=request["maxChars"],
                max_bullets=request["maxBullets"],
            )
        except ValueError as exc:
            self._error(422, "VALIDATION_FAILED", str(exc))
            return
        except Exception:
            logger.exception("Summarization failed")
            self._error(500, "INTERNAL_ERROR", "Summarization failed")
            return

        result["latencyMs"] = round((time.perf_counter() - started) * 1000, 2)
        self._send_json(200, result)

    def do_PUT(self) -> None:  # noqa: N802
        self._method_not_allowed("GET, POST")

    def do_PATCH(self) -> None:  # noqa: N802
        self._method_not_allowed("GET, POST")

    def do_DELETE(self) -> None:  # noqa: N802
        self._method_not_allowed("GET, POST")


def create_server(
    host: str = "127.0.0.1",
    port: int = 0,
    *,
    summarizer: Optional[ReviewSummarizer] = None,
    api_key: Any = _UNSET,
    settings: Optional[Settings] = None,
) -> SummarizerHTTPServer:
    resolved_settings = settings or Settings.from_env(
        api_key=None if api_key is _UNSET else str(api_key)
    )
    resolved_api_key = (
        resolved_settings.api_key if api_key is _UNSET else str(api_key or "").strip()
    )
    resolved_summarizer = summarizer or ReviewSummarizer(settings=resolved_settings)
    server = SummarizerHTTPServer(
        (host, int(port)),
        SummarizerRequestHandler,
        resolved_summarizer,
        resolved_api_key,
    )
    server.settings = resolved_settings  # type: ignore[attr-defined]
    return server


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    settings = Settings.from_env()
    server = create_server(
        host=settings.host,
        port=settings.port,
        settings=settings,
    )
    logger.info(
        "ai_model listening on %s:%s (modelVersion=%s, backend=%s, authConfigured=%s)",
        settings.host,
        settings.port,
        server.summarizer.model_version,
        server.summarizer.backend,
        bool(server.api_key),
    )
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        logger.info("Shutting down ai_model server")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
