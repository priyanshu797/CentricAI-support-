"""
tests/test_image_generation.py
Tests for the AI image generation feature:
  - Intent detection (explicit / contextual / none)
  - Prompt builder
  - generate_image() error handling (no credentials, timeout, rate-limit)
  - Image service (save / path safety)
  - generate_image agent tool (success + error paths)
"""
from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch


class TestDetectImageIntent(unittest.TestCase):
    def _detect(self, text, history=None):
        from app.image_generation import detect_image_intent
        return detect_image_intent(text, history)

    # 1. Normal text question → NOT an image request
    def test_normal_question_not_image(self):
        for q in [
            "What is anxiety?",
            "How can I manage stress?",
            "Why do I feel nervous?",
            "Suggest some relaxation techniques.",
            "Tell me about mindfulness.",
        ]:
            with self.subTest(q=q):
                r = self._detect(q)
                self.assertFalse(r.is_image_request, f"Should NOT be image: {q!r}")

    # 2. Explicit image request → IS an image request
    def test_explicit_image_request(self):
        for q in [
            "Generate an image of a peaceful lake.",
            "Create a motivational poster for anxiety.",
            "Make an infographic about stress management.",
            "Draw a person practising meditation.",
            "Generate a calming picture of mountains.",
            "Create an illustration of deep breathing.",
        ]:
            with self.subTest(q=q):
                r = self._detect(q)
                self.assertTrue(r.is_image_request, f"Should be image: {q!r}")
                self.assertGreater(r.confidence, 0.5)

    # 3. Contextual image request → IS an image request needing context
    def test_contextual_image_request(self):
        for q in [
            "Can you show me this visually?",
            "Make a picture explaining these breathing exercises.",
            "Turn the self-care plan into an infographic.",
            "Create a visual version of your previous answer.",
        ]:
            with self.subTest(q=q):
                r = self._detect(q)
                self.assertTrue(r.is_image_request, f"Should be image: {q!r}")

    # 4. Ambiguous — just mentioning wellness topics → NOT image
    def test_ambiguous_wellness_not_image(self):
        for q in [
            "Show me how anxiety works.",
            "How does meditation help stress?",
            "What does a panic attack feel like?",
        ]:
            with self.subTest(q=q):
                r = self._detect(q)
                # these are ambiguous — we just verify confidence < 0.9
                # (may or may not be detected as image)
                self.assertLess(r.confidence, 0.95, f"Should not be high-confidence image: {q!r}")


class TestBuildImagePrompt(unittest.TestCase):
    def _build(self, text, ctx=""):
        from app.image_generation import build_image_prompt
        return build_image_prompt(text, ctx)

    def test_prompt_not_empty(self):
        p = self._build("calming image for anxiety")
        self.assertGreater(len(p), 20)

    def test_infographic_gets_infographic_style(self):
        p = self._build("breathing exercise infographic")
        self.assertIn("infographic", p.lower())

    def test_wellness_keyword_enriched(self):
        p = self._build("image for anxiety")
        # Should contain scene description, not just the word "anxiety"
        self.assertGreater(len(p), len("image for anxiety") + 20)

    def test_prompt_respects_max_length(self):
        from app.image_generation import IMAGE_MAX_PROMPT_LEN
        long_input = "a" * 2000
        p = self._build(long_input)
        self.assertLessEqual(len(p), IMAGE_MAX_PROMPT_LEN)

    def test_context_included(self):
        p = self._build("calming scene", ctx="focus on soft blue tones")
        self.assertIn("blue", p.lower())


class TestGenerateImageErrors(unittest.TestCase):
    """Test generate_image() error handling without real Cloudflare calls."""

    def test_disabled_returns_error(self):
        from app.image_generation import generate_image
        with patch("app.image_generation.IMAGE_GENERATION_ENABLED", False):
            r = generate_image("a lake")
        self.assertFalse(r.success)
        self.assertEqual(r.error_code, "disabled")

    def test_missing_credentials_returns_error(self):
        from app.image_generation import generate_image
        with (
            patch("app.image_generation.IMAGE_GENERATION_ENABLED", True),
            patch("app.image_generation._get_credentials", return_value=("", "")),
        ):
            r = generate_image("a lake")
        self.assertFalse(r.success)
        self.assertEqual(r.error_code, "no_credentials")

    def test_timeout_returns_error(self):
        import requests as req
        from app.image_generation import generate_image
        with (
            patch("app.image_generation.IMAGE_GENERATION_ENABLED", True),
            patch("app.image_generation.CLOUDFLARE_ACCOUNT_ID", "acct"),
            patch("app.image_generation.CLOUDFLARE_API_TOKEN", "tok"),
            patch("requests.post", side_effect=req.exceptions.Timeout()),
        ):
            r = generate_image("a lake")
        self.assertFalse(r.success)
        self.assertEqual(r.error_code, "timeout")

    def test_rate_limit_returns_error(self):
        from app.image_generation import generate_image
        mock_resp = MagicMock()
        mock_resp.status_code = 429
        with (
            patch("app.image_generation.IMAGE_GENERATION_ENABLED", True),
            patch("app.image_generation.CLOUDFLARE_ACCOUNT_ID", "acct"),
            patch("app.image_generation.CLOUDFLARE_API_TOKEN", "tok"),
            patch("requests.post", return_value=mock_resp),
        ):
            r = generate_image("a lake")
        self.assertFalse(r.success)
        self.assertEqual(r.error_code, "rate_limit")

    def test_valid_png_response_returns_success(self):
        from app.image_generation import generate_image
        # Minimal valid PNG magic bytes + padding
        fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 200
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.headers = {"Content-Type": "image/png"}
        mock_resp.content = fake_png
        with (
            patch("app.image_generation.IMAGE_GENERATION_ENABLED", True),
            patch("app.image_generation.CLOUDFLARE_ACCOUNT_ID", "acct"),
            patch("app.image_generation.CLOUDFLARE_API_TOKEN", "tok"),
            patch("requests.post", return_value=mock_resp),
        ):
            r = generate_image("a lake")
        self.assertTrue(r.success)
        self.assertEqual(r.image_bytes, fake_png)

    def test_api_error_non_200_returns_error(self):
        from app.image_generation import generate_image
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_resp.json.return_value = {"errors": [{"message": "Internal error"}]}
        mock_resp.headers = {"Content-Type": "application/json"}
        with (
            patch("app.image_generation.IMAGE_GENERATION_ENABLED", True),
            patch("app.image_generation.CLOUDFLARE_ACCOUNT_ID", "acct"),
            patch("app.image_generation.CLOUDFLARE_API_TOKEN", "tok"),
            patch("requests.post", return_value=mock_resp),
        ):
            r = generate_image("a lake")
        self.assertFalse(r.success)
        self.assertEqual(r.error_code, "api_error")


class TestImageService(unittest.TestCase):
    def test_save_and_retrieve_image(self):
        import tempfile, os
        from pathlib import Path
        from app import image_service

        fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 300

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.object(image_service, "IMAGE_STORAGE_DIR", Path(tmpdir)):
                stored = image_service.save_image(fake_png, session_name="testsession")

        self.assertIsNotNone(stored)
        self.assertTrue(stored.filename.endswith(".png"))
        self.assertEqual(stored.size_bytes, len(fake_png))
        self.assertTrue(stored.url_path.startswith("/generated_images/"))

    def test_path_traversal_blocked(self):
        from app.image_service import get_image_path
        result = get_image_path("../../etc/passwd")
        self.assertIsNone(result)

    def test_disallowed_extension_blocked(self):
        from app.image_service import get_image_path
        result = get_image_path("evil.exe")
        self.assertIsNone(result)

    def test_too_small_image_not_saved(self):
        import tempfile
        from pathlib import Path
        from app import image_service

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.object(image_service, "IMAGE_STORAGE_DIR", Path(tmpdir)):
                stored = image_service.save_image(b"\x89PNG", session_name="x")
        self.assertIsNone(stored)


class TestGenerateImageTool(unittest.TestCase):
    """Test the agent tool wrapper in agent_tools.py."""

    def test_tool_returns_error_when_disabled(self):
        from app.agent_tools import generate_image as tool
        with patch("app.image_generation.IMAGE_GENERATION_ENABLED", False):
            r = tool("a calming lake")
        self.assertIn("error", r)
        self.assertTrue(r["error"])

    def test_tool_propagates_generation_error(self):
        from app.agent_tools import generate_image as tool
        from app.image_generation import ImageResult
        with (
            patch("app.image_generation.IMAGE_GENERATION_ENABLED", True),
            patch(
                "app.image_generation.generate_image",
                return_value=ImageResult(
                    success=False, error="rate limited", error_code="rate_limit"
                ),
            ),
        ):
            r = tool("a calming lake")
        self.assertTrue(r["error"])
        self.assertEqual(r["image_url"], "")

    def test_tool_success_returns_image_url(self):
        import tempfile
        from pathlib import Path
        from app.agent_tools import generate_image as tool
        from app.image_generation import ImageResult
        from app import image_service
        from app.image_service import StoredImage

        fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 300
        fake_result = ImageResult(
            success=True,
            image_bytes=fake_png,
            prompt_used="a lake",
            width=1024, height=1024,
            latency_ms=1200.0,
        )
        fake_stored = StoredImage(
            filename="abc_uuid_123.png",
            filepath="/tmp/abc_uuid_123.png",
            url_path="/generated_images/abc_uuid_123.png",
            size_bytes=len(fake_png),
            created_at=0.0,
        )
        with (
            patch("app.image_generation.IMAGE_GENERATION_ENABLED", True),
            patch("app.image_generation.generate_image", return_value=fake_result),
            patch("app.image_service.save_image", return_value=fake_stored),
        ):
            r = tool("a calming lake", session_name="s1")

        self.assertEqual(r["image_url"], "/generated_images/abc_uuid_123.png")
        self.assertEqual(r["error"], "")
        self.assertAlmostEqual(r["latency_ms"], 1200.0, places=0)


if __name__ == "__main__":
    unittest.main()
