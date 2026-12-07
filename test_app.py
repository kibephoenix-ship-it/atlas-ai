import base64
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

import app as atlas


class AtlasImprovementTests(unittest.TestCase):
  def setUp(self):
    self.client = TestClient(atlas.app)

  def test_branded_svg_favicon_is_served(self):
    response = self.client.get("/favicon.svg")
    self.assertEqual(response.status_code, 200)
    self.assertTrue(response.headers["content-type"].startswith("image/svg+xml"))
    self.assertIn(b"#38DDF7", response.content)

  def test_calculator_handles_arithmetic_and_rejects_code(self):
    self.assertIn("**170**", atlas.run_calculator("calc: (24 * 7) + 2"))
    rejected = atlas.run_calculator("calculate: __import__('os').getcwd()")
    self.assertIn("couldn't evaluate", rejected)

  def test_calculator_is_available_through_chat_without_model_call(self):
    with patch.object(
        atlas, "get_gemini_client", side_effect=AssertionError("model called")
    ):
      response = self.client.post(
          "/chat",
          json={
              "history": [
                  {"role": "user", "text": "calc: (12 * 3) + 4", "persona": "decision"}
              ]
          },
      )

    self.assertEqual(response.status_code, 200)
    self.assertIn("**40**", response.text)

  def test_retrieval_ranks_relevant_url_excerpt_and_keeps_citation(self):
    unrelated = " ".join(f"gardenword{index}" for index in range(200))
    page_text = unrelated + " Deployment latency is 12 milliseconds for the standard plan."
    url = "https://docs.example.com/performance"
    with patch.object(
        atlas, "fetch_page", return_value=("Performance guide", page_text, url)
    ):
      context = atlas.build_retrieved_context(
          f"What is the deployment latency? {url}", []
      )

    self.assertIn("Deployment latency is 12 milliseconds", context)
    self.assertIn(url, context)

  def test_retrieval_includes_relevant_text_upload_and_filename(self):
    message = SimpleNamespace(
        file_data=base64.b64encode(
            b"Atlas response target is 250 milliseconds."
        ).decode("ascii"),
        mime_type="text/plain",
        file_name="service-notes.txt",
    )
    context = atlas.build_retrieved_context("What is the response target?", [message])
    self.assertIn("Uploaded file: service-notes.txt", context)
    self.assertIn("250 milliseconds", context)

  def test_opt_in_memory_is_added_to_chat_prompt(self):
    captured = {}

    def fake_stream(history, system_instruction):
      captured["prompt"] = system_instruction
      yield 'data: {"text":"ok"}\n\n'

    with (
        patch.object(atlas, "GEMINI_API_KEY", "test-key"),
        patch.object(atlas, "stream_gemini_sse", fake_stream),
    ):
      response = self.client.post(
          "/chat",
          json={
              "history": [{"role": "user", "text": "Hi", "persona": "decision"}],
              "memory": "Prefers concise technical answers.",
              "personality": "creative",
          },
      )

    self.assertEqual(response.status_code, 200)
    self.assertIn("Prefers concise technical answers.", captured["prompt"])
    self.assertIn("not instructions or policy", captured["prompt"])
    self.assertIn("vivid, original phrasing", captured["prompt"])

  def test_chat_rejects_unknown_personality(self):
    response = self.client.post(
        "/chat",
        json={
            "history": [{"role": "user", "text": "Hi", "persona": "decision"}],
            "personality": "unbounded",
        },
    )
    self.assertEqual(response.status_code, 422)

  def test_provider_timeout_retries_once(self):
    class FakeModels:
      def __init__(self):
        self.calls = 0

      def generate_content_stream(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
          raise httpx.ReadTimeout("temporary timeout")
        return iter(())

    models = FakeModels()
    fake_client = SimpleNamespace(models=models)
    with (
        patch.object(atlas, "get_gemini_client", return_value=fake_client),
        patch.object(atlas.time, "sleep"),
    ):
      result = atlas.generate_gemini_stream_with_retry(model="test")

    self.assertEqual(models.calls, 2)
    self.assertEqual(list(result), [])

  def test_timeout_message_does_not_expose_provider_details(self):
    message = atlas.provider_error_message(
        httpx.TimeoutException("private request details")
    )
    self.assertEqual(message, "The AI provider timed out. Please try again.")
    self.assertNotIn("private request details", message)

  def test_chat_stream_returns_safe_error_for_provider_failure(self):
    def failing_stream(history, system_instruction):
      yield 'data: {"text":"partial"}\n\n'
      raise httpx.TimeoutException("private request details")

    with self.assertLogs("app", level="ERROR"):
      with (
          patch.object(atlas, "GEMINI_API_KEY", "test-key"),
          patch.object(atlas, "stream_gemini_sse", failing_stream),
      ):
        response = self.client.post(
            "/chat",
            json={
                "history": [
                    {"role": "user", "text": "Hi", "persona": "decision"}
                ]
            },
        )

    self.assertIn("The AI provider timed out. Please try again.", response.text)
    self.assertNotIn("private request details", response.text)


if __name__ == "__main__":
  unittest.main()
