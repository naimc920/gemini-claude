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
    @patch.object(server, "_json_http")
    @patch.object(server, "client")
    def test_question_has_no_search(self, client, http):
        client.models.generate_content.return_value = SimpleNamespace(text="OK")
        self.assertEqual(server._preguntar("Pregunta"), "OK")
        client.models.generate_content.assert_called_once()
        http.assert_not_called()
        cfg = client.models.generate_content.call_args.kwargs["config"]
        self.assertFalse(cfg.tools)
        self.assertEqual(cfg.thinking_config.thinking_level.upper(), "LOW")

    @patch.object(server, "TAVILY_API_KEY", "")
    @patch.object(server, "client")
    def test_general_research_needs_free_key(self, client):
        self.assertIn("TAVILY_API_KEY", server._preguntar("Nuevo álbum de un artista", True))
        client.models.generate_content.assert_not_called()

    @patch.object(server, "_json_http")
    @patch.object(server, "client")
    def test_explicit_btc_research(self, client, http):
        client.models.generate_content.return_value = SimpleNamespace(text="OK")
        http.return_value = {"data": {"amount": "45000.01", "currency": "USD"}}
        answer = server._preguntar("¿Cuál es el precio actual de Bitcoin en USD?", True)
        self.assertIn("api.coinbase.com", answer)
        http.assert_called_once_with("https://api.coinbase.com/v2/prices/BTC-USD/spot")
        client.models.generate_content.assert_called_once()
        self.assertIn("45000.01 USD", client.models.generate_content.call_args.kwargs["contents"])
        self.assertFalse(client.models.generate_content.call_args.kwargs["config"].tools)

    @patch.object(server, "TAVILY_API_KEY", "fake-test-only")
    @patch.object(server, "_json_http")
    @patch.object(server, "client")
    def test_general_research(self, client, http):
        client.models.generate_content.return_value = SimpleNamespace(text="OK")
        http.return_value = {"results": [{"title": "Official source", "url": "https://example.com/news", "content": "New album"}]}
        answer = server._preguntar("[INVESTIGAR_WEB] ¿Cuál es el álbum más reciente?", False)
        self.assertIn("https://example.com/news", answer)
        http.assert_called_once()
        self.assertEqual(http.call_args.args[0], "https://api.tavily.com/search")
        self.assertIn("álbum", http.call_args.kwargs["payload"]["query"])
        self.assertIn("New album", client.models.generate_content.call_args.kwargs["contents"])
        self.assertNotIn("fake-test-only", client.models.generate_content.call_args.kwargs["contents"])

    @patch.object(server, "client")
    def test_quota_failure_is_clear_and_not_retried(self, client):
        client.models.generate_content.side_effect = errors.ClientError(
            429, {"error": {"code": 429, "message": "private-detail", "status": "RESOURCE_EXHAUSTED"}}
        )
        answer = server._preguntar("Pregunta")
        self.assertIn("429", answer)
        self.assertNotIn("private-detail", answer)
        client.models.generate_content.assert_called_once()

    @patch.object(server, "client")
    def test_empty_question_avoids_api(self, client):
        self.assertIn("pregunta", server._preguntar("   "))
        client.models.generate_content.assert_not_called()

    @patch.object(server, "_json_http")
    @patch.object(server, "client")
    def test_search_failure_never_calls_gemini(self, client, http):
        http.side_effect = server.ResearchError("Límite de uso")
        self.assertIn("Límite", server._preguntar("Precio actual del Bitcoin", True))
        client.models.generate_content.assert_not_called()

    @patch.object(server, "EXA_API_KEY", "test-exa")
    @patch.object(server, "TAVILY_API_KEY", "test-tavily")
    @patch.object(server, "_json_http")
    @patch.object(server, "client")
    def test_multiple_search_engines(self, client, http):
        http.side_effect = [
            {"results": [{"title": "A", "url": "https://example.com/a", "content": "one"}]},
            {"results": [{"title": "B", "url": "https://example.org/b", "highlights": ["two"]}]},
        ]
        client.models.generate_content.return_value = SimpleNamespace(text="Comparación")
        answer = server._preguntar("Último álbum de ejemplo", True)
        self.assertIn("Tavily", answer)
        self.assertIn("Exa", answer)
        self.assertEqual(http.call_count, 2)
        client.models.generate_content.assert_called_once()

    @patch.object(server, "NVIDIA_API_KEY", "")
    @patch.object(server, "_json_http")
    def test_nvidia_missing_key(self, http):
        self.assertIn("NVIDIA_API_KEY", server._nvidia("Razona", "kimi"))
        http.assert_not_called()

    @patch.object(server, "NVIDIA_API_KEY", "fake-nvidia-test")
    @patch.object(server, "_json_http")
    def test_nvidia_models(self, http):
        http.return_value = {"choices": [{"message": {"content": "Respuesta", "reasoning_content": "No mostrar"}}]}
        for model, expected in server.NVIDIA_MODELS.items():
            result = server._nvidia("Resuelve 2+2", model)
            self.assertIn(expected, result)
            self.assertIn("Respuesta", result)
            self.assertNotIn("No mostrar", result)
            self.assertEqual(http.call_args.kwargs["payload"]["model"], expected)
        self.assertEqual(http.call_count, len(server.NVIDIA_MODELS))

    @patch.object(server, "NVIDIA_API_KEY", "fake-nvidia-test")
    @patch.object(server, "_json_http")
    def test_nvidia_diagnostic_no_retry_or_secret(self, http):
        http.side_effect = server.ResearchError("private detail", 403)
        result = server._nvidia("Prueba breve", "nemotron")
        self.assertIn("403", result)
        self.assertNotIn("private detail", result)
        http.assert_called_once()
        self.assertEqual(http.call_args.kwargs["payload"]["reasoning_effort"], "medium")

    @patch.object(server, "NVIDIA_API_KEY", "fake-nvidia-test")
    @patch.object(server, "_json_http")
    def test_kimi_small_request_reduces_reasoning(self, http):
        http.return_value = {"choices": [{"message": {"content": "OK"}}]}
        self.assertIn("OK", server._nvidia("2+2", "kimi"))
        self.assertEqual(http.call_args.kwargs["payload"]["reasoning_effort"], "low")

    @patch.object(server, "NVIDIA_API_KEY", "fake-nvidia-test")
    @patch.object(server, "_json_http")
    def test_nvidia_404_reads_catalog_without_retrying_inference(self, http):
        http.side_effect = [server.ResearchError("private detail", 404),
                            {"data": [{"id": "nvidia/nemotron-example"}]}]
        result = server._nvidia("Prueba", "nemotron")
        self.assertIn("404", result)
        self.assertIn("no enumera", result)
        self.assertIn("nvidia/nemotron-example", result)
        self.assertEqual(http.call_count, 2)
        self.assertEqual(http.call_args.args[0], "https://integrate.api.nvidia.com/v1/models")


if __name__ == "__main__":
    unittest.main()
