import json
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from app.server import create_server

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts"
API_KEY = "test-secret"

SAMPLE_REVIEWS = [
    {"id": "r1", "rating": 5, "comment": "Very professional and punctual service."},
    {"id": "r2", "rating": 5, "comment": "Friendly staff and fair price."},
    {"id": "r3", "rating": 2, "comment": "The repair was late and the tap still drips."},
]


class ServerContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.config import Settings

        settings = Settings.from_env(artifact_dir=ARTIFACT_DIR, api_key=API_KEY)
        cls.server = create_server("127.0.0.1", 0, api_key=API_KEY, settings=settings)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(
            target=cls.server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def request(self, method, path, body=None, headers=None):
        data = None
        if body is not None:
            data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data,
            method=method,
            headers=headers or {},
        )
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read().decode("utf-8")), dict(response.headers)
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8")
                return exc.code, json.loads(body), dict(exc.headers)
            finally:
                exc.close()

    def auth_headers(self):
        return {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

    def test_health_is_public_and_reports_model(self):
        status, payload, _headers = self.request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ok")
        self.assertTrue(payload["ready"])
        self.assertTrue(payload["authConfigured"])
        self.assertIn("modelVersion", payload)
        self.assertIn("backend", payload)
        self.assertIn("uptimeSeconds", payload)

    def test_summarize_requires_api_key(self):
        status, payload, headers = self.request(
            "POST",
            "/summarize",
            {"providerName": "Demo", "reviews": SAMPLE_REVIEWS},
            {"Content-Type": "application/json"},
        )
        self.assertEqual(status, 401)
        self.assertEqual(payload["error"]["code"], "UNAUTHORIZED")
        self.assertIn("Bearer", headers.get("WWW-Authenticate", ""))

        status, payload, _ = self.request(
            "POST",
            "/summarize",
            {"providerName": "Demo", "reviews": SAMPLE_REVIEWS},
            {"Content-Type": "application/json", "X-API-Key": "wrong"},
        )
        self.assertEqual(status, 401)
        self.assertEqual(payload["error"]["code"], "UNAUTHORIZED")

    def test_summarize_contract_with_bearer_and_x_api_key(self):
        status, payload, _headers = self.request(
            "POST",
            "/summarize",
            {
                "providerId": "p-1",
                "providerName": "Demo Provider",
                "reviews": SAMPLE_REVIEWS,
                "maxBullets": 3,
            },
            self.auth_headers(),
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["source"], "ai_model")
        self.assertEqual(payload["modelVersion"], "sbrev-hybrid-v1")
        self.assertEqual(payload["reviewCount"], 3)
        self.assertIn(payload["backend"], {"hybrid-extractive", "seq2seq"})
        self.assertTrue(payload["grounded"])
        self.assertTrue(payload["summary"].startswith("• "))
        self.assertIn("latencyMs", payload)

        status, payload, _ = self.request(
            "POST",
            "/summarize",
            {"providerName": "Demo Provider", "reviews": SAMPLE_REVIEWS},
            {"Content-Type": "application/json", "X-API-Key": API_KEY},
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["summary"].startswith("• "))

    def test_validation_errors(self):
        status, payload, _ = self.request(
            "POST", "/summarize", b"{not json", self.auth_headers()
        )
        self.assertEqual(status, 400)
        self.assertEqual(payload["error"]["code"], "INVALID_JSON")

        status, payload, _ = self.request(
            "POST",
            "/summarize",
            {"providerName": "Demo", "reviews": []},
            self.auth_headers(),
        )
        self.assertEqual(status, 422)
        self.assertEqual(payload["error"]["code"], "NO_REVIEWS")

        status, payload, _ = self.request(
            "POST",
            "/summarize",
            {"providerName": "Demo", "reviews": [{"rating": 9, "comment": "bad"}]},
            self.auth_headers(),
        )
        self.assertEqual(status, 422)
        self.assertEqual(payload["error"]["code"], "VALIDATION_FAILED")

        status, payload, _ = self.request(
            "POST",
            "/summarize",
            {"providerName": "Demo", "reviews": SAMPLE_REVIEWS, "maxBullets": 99},
            self.auth_headers(),
        )
        self.assertEqual(status, 422)
        self.assertEqual(payload["error"]["code"], "VALIDATION_FAILED")

        status, payload, _ = self.request(
            "POST",
            "/summarize",
            {"providerName": "Demo", "reviews": [{"rating": "5", "comment": "bad type"}]},
            self.auth_headers(),
        )
        self.assertEqual(status, 422)
        self.assertEqual(payload["error"]["code"], "VALIDATION_FAILED")

    def test_pii_not_returned(self):
        status, payload, _ = self.request(
            "POST",
            "/summarize",
            {
                "providerName": "Demo",
                "reviews": [
                    {"rating": 5, "comment": "Call 0911223344 or email me@example.com for service."},
                    {"rating": 5, "comment": "Very professional, friendly and punctual."},
                ],
            },
            self.auth_headers(),
        )
        self.assertEqual(status, 200)
        self.assertNotIn("0911223344", payload["summary"])
        self.assertNotIn("me@example.com", payload["summary"])

    def test_routes_and_methods(self):
        status, payload, _ = self.request("GET", "/unknown")
        self.assertEqual(status, 404)
        self.assertEqual(payload["error"]["code"], "NOT_FOUND")

        status, payload, headers = self.request("GET", "/summarize")
        self.assertEqual(status, 405)
        self.assertEqual(headers.get("Allow"), "POST")
        self.assertEqual(payload["error"]["code"], "METHOD_NOT_ALLOWED")

        status, _payload, headers = self.request(
            "DELETE", "/summarize", headers=self.auth_headers()
        )
        self.assertEqual(status, 405)
        self.assertEqual(headers.get("Allow"), "GET, POST")

    def test_summarize_unavailable_without_configured_api_key(self):
        server = create_server("127.0.0.1", 0, api_key="")
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        thread.start()
        try:
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/summarize",
                data=json.dumps({"providerName": "Demo", "reviews": SAMPLE_REVIEWS}).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(request, timeout=5)
            self.assertEqual(ctx.exception.code, 503)
            try:
                payload = json.loads(ctx.exception.read().decode("utf-8"))
            finally:
                ctx.exception.close()
            self.assertEqual(payload["error"]["code"], "AI_MODEL_AUTH_NOT_CONFIGURED")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
