"""HTTP API tests."""

import unittest

from fastapi.testclient import TestClient

from agent_platform.api.app import app


class TestAPI(unittest.TestCase):

    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_root(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["service"],
            "enterprise-agent-platform",
        )

    def test_health(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json(),
            {"status": "ok"},
        )

    def test_not_found(self):
        response = self.client.get("/not-found")

        self.assertEqual(response.status_code, 404)

    def test_method_not_allowed(self):
        response = self.client.post("/health")

        self.assertEqual(response.status_code, 405)

    def test_openapi_schema(self):
        response = self.client.get("/openapi.json")

        self.assertEqual(response.status_code, 200)

        schema = response.json()

        self.assertIn("/health", schema["paths"])

        self.assertIn(
            "get",
            schema["paths"]["/health"],
        )


if __name__ == "__main__":
    unittest.main()
