"""Tests for modular API routes."""

import unittest

from fastapi.testclient import TestClient

from agent_platform.api.app import app


class TestAPIRoutes(unittest.TestCase):

    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_list_sessions(self):
        response = self.client.get(
            "/api/v1/sessions"
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["total"], 3)
        self.assertEqual(
            len(response.json()["items"]),
            3,
        )

    def test_session_pagination(self):
        response = self.client.get(
            "/api/v1/sessions",
            params={"offset": 1, "limit": 1},
        )

        self.assertEqual(response.status_code, 200)

        items = response.json()["items"]

        self.assertEqual(len(items), 1)
        self.assertEqual(
            items[0]["session_id"],
            "session-002",
        )

    def test_invalid_limit(self):
        response = self.client.get(
            "/api/v1/sessions",
            params={"limit": 10000},
        )

        self.assertEqual(response.status_code, 422)

    def test_get_session(self):
        response = self.client.get(
            "/api/v1/sessions/session-002"
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["title"],
            "AI Agent Learning",
        )

    def test_session_not_found(self):
        response = self.client.get(
            "/api/v1/sessions/not-found"
        )

        self.assertEqual(response.status_code, 404)

    def test_chat_preview(self):
        response = self.client.post(
            "/api/v1/chat/preview",
            json={"message": "Hello"},
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json(),
            {
                "message": "Hello",
                "mode": "preview",
            },
        )

    def test_empty_message(self):
        response = self.client.post(
            "/api/v1/chat/preview",
            json={"message": "   "},
        )

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
