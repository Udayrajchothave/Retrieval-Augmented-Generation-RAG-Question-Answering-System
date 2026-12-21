"""Offline end-to-end checks for the Streamlit dropdown and provider routing."""

import os
import tempfile
import unittest
from unittest.mock import patch

import httpx
import numpy as np
from streamlit.testing.v1 import AppTest

import providers
import rag


def vector(t):
    return [float("jaipur" in t.lower()), 1.0] + [0.0] * 766


def respond(url, *, json, headers, **kwargs):
    if url.endswith(":embedContent"):
        data = {"embedding": {"values": vector(json["content"]["parts"][0]["text"])}}
    elif url.endswith("/embeddings"):
        data = {
            "data": [
                {"embedding": vector(t), "index": i}
                for i, t in reversed(list(enumerate(json["input"])))
            ]
        }
    else:
        data = {
            "choices": [{"message": {"content": "October [1]"}}],
            "model": json["model"],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 4,
                "total_tokens": 124,
            },
        }
    return httpx.Response(200, request=httpx.Request("POST", url), json=data)


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, STRATA_DATA=self.temp))
        self.http = self.enterContext(
            patch.object(providers.httpx, "post", side_effect=respond)
        )
        local = self.enterContext(patch.object(providers, "local_model"))
        local.return_value.embed.side_effect = lambda texts: [
            np.array(vector(t)) for t in texts
        ]

    def test_dropdown_and_index_isolation(self):
        t = AppTest.from_file("app.py", default_timeout=15).run()
        self.assertFalse(t.exception)
        self.addCleanup(rag.db.close)

        def click(label):
            next(btn for btn in t.button if btn.label == label).click().run()
            self.assertFalse(t.exception)

        click("Try example PDF")
        for provider in ["Gemini", "Groq", "OpenAI"]:
            t.selectbox[0].select(provider).run()
            self.assertFalse(t.exception)
            self.assertEqual(t.metric[0].value, "0")
            self.assertEqual([x.label for x in t.selectbox], ["Model provider"])
            self.assertEqual([x.label for x in t.text_input], [provider + " API key"])
            self.assertEqual([x.label for x in t.slider], ["Retrieved chunks"])
            self.assertEqual(t.text_input[0].proto.type, 1)  # masked password field
            self.assertEqual(t.slider[0].value, 3)
            self.http.reset_mock()
            t.text_input[0].set_value(provider + "-fixture").run()
            click("Index document")
            self.assertEqual(t.metric[0].value, "3")
            t.chat_input[0].set_value("When does Jaipur open?").run()
            self.assertFalse(t.exception)
            self.assertEqual(t.metric[2].value, "124")
            self.assertEqual(t.session_state["history"][0][1]["llm"], providers.MODELS[provider])
            self.assertEqual(len(t.session_state["history"][0][1]["sources"]), 3)
            self.assertEqual(t.session_state["history"][0][1]["sources"][0]["page"], 3)
            for call in self.http.call_args_list:
                self.assertIn(provider + "-fixture", str(call.kwargs["headers"]))
                self.assertNotIn("-fixture", str(call.kwargs["json"]))
            self.assertEqual(
                self.http.call_args.args[0],
                providers.BASE[provider] + "/chat/completions",
            )
        t.selectbox[0].select("Groq").run()
        self.assertEqual(t.metric[0].value, "3")
        self.assertEqual(t.metric[2].value, "—")
        t.text_input[0].set_value("Groq-fixture").run()
        t.slider[0].set_value(1).run()
        t.chat_input[0].set_value("When does Jaipur open?").run()
        self.assertEqual(t.metric[1].value, "1")
        self.assertEqual(t.metric[2].value, "124")
        t.selectbox[0].select("File search (no API)").run()
        self.assertFalse(t.exception)
        self.assertFalse(t.text_input)
        self.http.reset_mock()
        t.chat_input[0].set_value("Jaipur").run()
        self.assertEqual(t.metric[1].value, "1")
        self.http.assert_not_called()

    def test_automatic_config_for_every_provider(self):
        for name, embedder in {"Gemini": "Gemini", "Groq": "Local", "OpenAI": "OpenAI", "Ollama": "Ollama"}.items():
            cfg = providers.automatic_config(name, "example")
            self.assertEqual(cfg.provider, name)
            self.assertEqual(cfg.model, providers.MODELS[name])
            self.assertEqual(cfg.embedder, embedder)
            self.assertEqual(cfg.collection, providers.COLLECTIONS[embedder])

    def test_groq_current_default(self):
        self.assertEqual(providers.MODELS["Groq"], "openai/gpt-oss-20b")
        cfg = providers.Config("Groq", providers.MODELS["Groq"], "Local", "fixture")
        providers.chat(cfg, [])
        self.assertEqual(self.http.call_args.kwargs["json"]["model"], "openai/gpt-oss-20b")
        self.assertEqual(self.http.call_args.kwargs["json"]["reasoning_effort"], "low")

    def test_quota_diagnostic(self):
        self.http.side_effect = None
        self.http.return_value = httpx.Response(
            429, request=httpx.Request("POST", "https://example.org"),
            json={"error": {"code": "insufficient_quota"}}
        )
        cfg = providers.Config("OpenAI", "example", "Local", "fixture")
        with self.assertRaisesRegex(rag.DocumentError, "credits exhausted"):
            providers.chat(cfg, [])

    def test_cross_provider_credentials(self):
        cfg = providers.Config("Groq", "example", "OpenAI", "chat-key", "vector-key")
        providers.embeddings(cfg, ["text"], "query")
        self.assertEqual(
            self.http.call_args.kwargs["headers"]["Authorization"], "Bearer vector-key"
        )
        providers.chat(cfg, [])
        self.assertEqual(
            self.http.call_args.kwargs["headers"]["Authorization"], "Bearer chat-key"
        )
        self.assertNotIn("-key", repr(cfg))

    def test_key_errors_redacted(self):
        cfg = providers.Config("Gemini", "example", "Gemini", "private-fixture")
        self.http.side_effect = None
        for code in [400, 401, 403, 404, 429, 503]:
            self.http.return_value = httpx.Response(
                code, request=httpx.Request("POST", "https://example.org"), text=cfg.key
            )
            with self.assertRaises(rag.DocumentError) as exc:
                providers.chat(cfg, [])
            self.assertNotIn(cfg.key, str(exc.exception))
            self.assertEqual(exc.exception.code, code)

    def test_missing_key_blocks_call(self):
        with self.assertRaises(rag.DocumentError):
            providers.chat(providers.Config("Groq"), [])
        self.http.assert_not_called()
