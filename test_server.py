import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ["MCP_SECRET"] = "test-not-a-secret"
os.environ["GEMINI_API_KEY"] = "test-not-an-api-key"
with patch("google.genai.Client"):
    import server
from google.genai import errors


class ServerTests(unittest.TestCase):
    @patch.object(server, "client")
    def test_question_has_no_search(self, client):
        client.models.generate_content.return_value = SimpleNamespace(text="OK")
        self.assertEqual(server._preguntar("Pregunta"), "OK")
        client.models.generate_content.assert_called_once()
        cfg = client.models.generate_content.call_args.kwargs["config"]
        self.assertFalse(cfg.tools)
        self.assertEqual(cfg.thinking_config.thinking_level.upper(), "LOW")

    @patch.object(server, "WEB_SEARCH_ENABLED", False)
    @patch.object(server, "client")
    def test_research_blocked_without_opt_in(self, client):
        self.assertIn("desactivada", server._preguntar("Investiga", True))
        client.models.generate_content.assert_not_called()

    @patch.object(server, "WEB_SEARCH_ENABLED", True)
    @patch.object(server, "client")
    def test_explicit_research(self, client):
        client.models.generate_content.return_value = SimpleNamespace(text="OK")
        self.assertEqual(server._preguntar("Investiga", True), "OK")
        client.models.generate_content.assert_called_once()
        cfg = client.models.generate_content.call_args.kwargs["config"]
        self.assertIsNotNone(cfg.tools[0].google_search)

    @patch.object(server, "client")
    def test_quota_failure_is_clear_and_not_retried(self, client):
        client.models.generate_content.side_effect = errors.ClientError(
            429, {"error": {"code": 429, "message": "sensitive-private-detail", "status": "RESOURCE_EXHAUSTED"}}
        )
        answer = server._preguntar("Pregunta")
        self.assertIn("429", answer)
        self.assertNotIn("sensitive-private-detail", answer)
        client.models.generate_content.assert_called_once()

    @patch.object(server, "client")
    def test_empty_question_avoids_api(self, client):
        self.assertIn("pregunta", server._preguntar("   "))
        client.models.generate_content.assert_not_called()


if __name__ == "__main__":
    unittest.main()
