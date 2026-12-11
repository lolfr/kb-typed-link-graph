"""The OpenAI-compatible client, tested against a fake `urlopen` (no network)."""
import io
import json
import urllib.error

import pytest

from kbgraph.llm import LLMError, OpenAICompatibleClient, extract_json, prompt_key

SCHEMA = {"type": "object"}


class FakeOpener:
    """Answers each request with the next item of `answers`: a dict (JSON body),
    a str (assistant content), or an exception."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    def __call__(self, req, timeout=None):
        self.requests.append((req, json.loads(req.data)))
        ans = self.answers.pop(0)
        if isinstance(ans, Exception):
            raise ans
        if isinstance(ans, str):
            ans = {"choices": [{"message": {"content": ans}}]}
        return io.BytesIO(json.dumps(ans).encode())


def client(opener, **kw):
    return OpenAICompatibleClient(base_url="http://llm.example.internal/v1", model="m",
                                  opener=opener, **kw)


def http_error(code):
    return urllib.error.HTTPError("u", code, "err", {}, io.BytesIO(b""))


def test_schema_path_used_first():
    op = FakeOpener('{"links": []}')
    obj, label = client(op, label="LBL").complete_json("p", SCHEMA)
    assert obj == {"links": []} and label == "LBL"
    req, body = op.requests[0]
    assert req.full_url == "http://llm.example.internal/v1/chat/completions"
    assert body["response_format"]["type"] == "json_schema" and body["temperature"] == 0


def test_fallback_when_server_rejects_response_format():
    op = FakeOpener(http_error(400), 'Sure! ```json\n{"links": [1]}\n```')
    obj, _ = client(op).complete_json("p", SCHEMA)
    assert obj == {"links": [1]}
    _, body = op.requests[1]
    assert "response_format" not in body and "schema" in body["messages"][1]["content"]


def test_fallback_when_output_is_not_json():
    op = FakeOpener("I cannot answer", '{"ok": true}')
    assert client(op).complete_json("p", SCHEMA)[0] == {"ok": True}


def test_error_after_fallback():
    op = FakeOpener("nope", "still nope")
    with pytest.raises(LLMError):
        client(op).complete_json("p", SCHEMA)


def test_unreachable_server():
    op = FakeOpener(urllib.error.URLError("refused"), urllib.error.URLError("refused"))
    with pytest.raises(LLMError, match="unreachable"):
        client(op).complete_json("p", SCHEMA)


def test_api_key_header_only_when_set():
    op = FakeOpener('{}', '{}')
    client(op, api_key="k").complete_json("p", SCHEMA)
    client(op, api_key="").complete_json("p", SCHEMA)
    assert op.requests[0][0].get_header("Authorization") == "Bearer k"
    assert op.requests[1][0].get_header("Authorization") is None


def test_base_url_required(monkeypatch):
    monkeypatch.delenv("KBGRAPH_LLM_BASE_URL", raising=False)
    with pytest.raises(LLMError):
        OpenAICompatibleClient()


def test_env_configuration(monkeypatch):
    monkeypatch.setenv("KBGRAPH_LLM_BASE_URL", "http://h/v1/")
    monkeypatch.setenv("KBGRAPH_LLM_MODEL", "a-very-long-model-name-q4")
    c = OpenAICompatibleClient(opener=FakeOpener())
    assert c.base_url == "http://h/v1" and c.label == "a-very-long-mode"


def test_extract_json():
    assert extract_json('noise {"a": {"b": 1}} trailing {"c": 2}') == {"a": {"b": 1}}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_prompt_key():
    assert prompt_key("SUBJECT ARTICLE #12 \"x\"\n#3 \"y\"") == "links:12"
    assert prompt_key("intro\nARTICLE A #4 \"a\"\ntext\nARTICLE B #9 \"b\"") == "reeval:4-9"
    assert prompt_key("cluster:\n#9 \"a\" — x\n#2 \"b\" — y") == "route:2,9"
