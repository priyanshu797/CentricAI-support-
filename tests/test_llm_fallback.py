from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from app import llm_fallback

MESSAGES = [{"role": "user", "content": "hello"}]


def _groq_client(create):
    return SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=create),
        )
    )


class LlmFallbackStreamingTests(unittest.TestCase):
    def test_groq_stream_uses_supported_arguments(self) -> None:
        calls: list[dict] = []
        chunk = SimpleNamespace(
            usage=None,
            choices=[SimpleNamespace(delta=SimpleNamespace(content="hello"))],
        )

        def create(**kwargs):
            calls.append(kwargs)
            return iter([chunk])

        with patch.object(llm_fallback, "_get_groq", return_value=_groq_client(create)):
            chunks, provider = llm_fallback.llm_chat(MESSAGES, stream=True)

        self.assertEqual(provider, "groq")
        self.assertEqual("".join(chunks), "hello")
        self.assertTrue(calls[0]["stream"])
        self.assertNotIn("stream_options", calls[0])
        self.assertEqual(calls[0]["model"], llm_fallback.GROQ_MODEL)

    def test_stream_creation_error_falls_back_before_iteration(self) -> None:
        def failed_create(**_kwargs):
            raise TypeError(
                "Completions.create() got an unexpected keyword argument "
                "'stream_options'"
            )

        create = Mock(return_value=iter([
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="fallback"))]),
        ]))

        with (
            patch.object(
                llm_fallback,
                "_get_groq",
                return_value=_groq_client(failed_create),
            ),
            patch.object(llm_fallback, "_get_gemini", return_value=_groq_client(create)),
        ):
            chunks, provider = llm_fallback.llm_chat(MESSAGES, stream=True)

        self.assertEqual(provider, "gemini")
        self.assertEqual("".join(chunks), "fallback")
        self.assertNotIn("temperature", create.call_args.kwargs)
        self.assertNotIn("max_completion_tokens", create.call_args.kwargs)
        self.assertEqual(create.call_args.kwargs["max_tokens"], 2000)
        self.assertEqual(create.call_args.kwargs["model"], llm_fallback.GEMINI_MODEL)
        self.assertNotIn("reasoning_effort", create.call_args.kwargs)

    def test_skip_groq_uses_gemini_directly(self) -> None:
        create = Mock(return_value=iter([
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="gemini only"))]),
        ]))

        with (
            patch.object(llm_fallback, "_get_groq") as get_groq,
            patch.object(llm_fallback, "_get_gemini", return_value=_groq_client(create)),
        ):
            chunks, provider = llm_fallback.llm_chat(
                MESSAGES,
                stream=True,
                skip_groq=True,
            )

        self.assertEqual(provider, "gemini")
        self.assertEqual("".join(chunks), "gemini only")
        get_groq.assert_not_called()

    def test_non_streaming_fallback_preserves_messages_and_usage(self) -> None:
        messages = [{"role": "system", "content": "Be helpful"}, *MESSAGES]
        create = Mock(return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))],
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=3),
        ))
        with (
            patch.object(llm_fallback, "_get_groq", return_value=_groq_client(
                Mock(side_effect=RuntimeError("Primary unavailable")))),
            patch.object(llm_fallback, "_get_gemini", return_value=_groq_client(create)),
        ):
            result = llm_fallback.llm_chat(messages, max_tokens=100)
        self.assertEqual(result, ("answer", 12, 3, "gemini"))
        self.assertEqual(create.call_args.kwargs["messages"], messages)
        self.assertEqual(create.call_args.kwargs["max_tokens"], 100)

    def test_missing_fallback_key_raises_runtime_error(self) -> None:
        with (
            patch.object(llm_fallback, "_get_groq", return_value=None),
            patch.object(llm_fallback, "GEMINI_API_KEY", ""),
            patch.object(llm_fallback, "_gemini_client", None),
        ):
            with self.assertRaisesRegex(RuntimeError, "Both Groq and Gemini are unavailable"):
                llm_fallback.llm_chat(MESSAGES)

    def test_fallback_stream_setup_error_is_wrapped(self) -> None:
        with (
            patch.object(llm_fallback, "_get_groq", return_value=None),
            patch.object(llm_fallback, "_get_gemini", return_value=_groq_client(
                Mock(side_effect=RuntimeError("Fallback unavailable")))),
        ):
            with self.assertRaisesRegex(RuntimeError, "Both Groq and Gemini failed"):
                llm_fallback.llm_chat(MESSAGES, stream=True)

    def test_stream_usage_only_chunk_is_handled(self) -> None:
        create = Mock(return_value=iter([
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="hello"))]),
            SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=12, completion_tokens=1)),
        ]))
        # MagicMock so the production `with _obs.generation(...)` context
        # manager call works; we then assert the accumulated usage was recorded.
        observer = MagicMock()
        with (
            patch.object(llm_fallback, "_get_gemini", return_value=_groq_client(create)),
            patch.object(llm_fallback, "_obs", return_value=observer),
        ):
            chunks, provider = llm_fallback.llm_chat(MESSAGES, stream=True, skip_groq=True, trace=object())
            self.assertEqual("".join(chunks), "hello")
        self.assertEqual(provider, "gemini")
        # pt=12, ct=1 come from the usage-only final chunk
        self.assertEqual(
            observer.generation.call_args.kwargs["usage"],
            {"input": 12, "output": 1, "total": 13},
        )


if __name__ == "__main__":
    unittest.main()
