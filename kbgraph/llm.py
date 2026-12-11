"""Model clients.

`OpenAICompatibleClient` talks to any server exposing ``POST /v1/chat/completions``
(llama.cpp ``llama-server``, Ollama, vLLM, LM Studio, a hosted API...). In the
original deployment the calls went through a private LLM router to a local
quantised model; here the endpoint is plain configuration.

Environment:
    KBGRAPH_LLM_BASE_URL   e.g. http://localhost:8080/v1   (required for real runs)
    KBGRAPH_LLM_MODEL      model name sent to the server   (default: "local")
    KBGRAPH_LLM_API_KEY    bearer token, if the server wants one (optional)
    KBGRAPH_LLM_LABEL      short label stored with each link (default: model name, 16 chars)
    KBGRAPH_LLM_TIMEOUT    seconds per call (default: 320)

`ScriptedClient` replays canned answers; it is what the tests and the bundled
example use, so neither needs a network or a GPU.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

from .prompts import SYSTEM


class LLMError(RuntimeError):
    pass


def extract_json(text: str):
    """First JSON object in `text`; tolerates ```json fences and leading chatter."""
    s = re.sub(r"```(?:json)?", "", text or "")
    i = s.find("{")
    if i < 0:
        raise ValueError("no JSON object in model output")
    obj, _ = json.JSONDecoder().raw_decode(s[i:])
    return obj


class OpenAICompatibleClient:
    """Two-step call, as in the original batch:

    1. ``response_format: json_schema`` with temperature 0 (constrained decoding
       where the server supports it);
    2. if the server rejects that or returns non-JSON, retry once with the
       schema pasted in the prompt and the JSON extracted from free text.

    Either way the result is only a *proposal*: it still goes through
    :mod:`kbgraph.validate`.
    """

    def __init__(self, base_url=None, model=None, api_key=None, label=None, timeout=None,
                 opener=urllib.request.urlopen):
        self.base_url = (base_url or os.environ.get("KBGRAPH_LLM_BASE_URL") or "").rstrip("/")
        if not self.base_url:
            raise LLMError("KBGRAPH_LLM_BASE_URL is not set")
        self.model = model or os.environ.get("KBGRAPH_LLM_MODEL") or "local"
        self.api_key = api_key if api_key is not None else os.environ.get("KBGRAPH_LLM_API_KEY")
        self.label = (label or os.environ.get("KBGRAPH_LLM_LABEL") or self.model)[:16]
        self.timeout = float(timeout or os.environ.get("KBGRAPH_LLM_TIMEOUT") or 320)
        self._open = opener

    def _post(self, payload: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.base_url + "/chat/completions",
                                     data=json.dumps(payload).encode(), headers=headers)
        try:
            with self._open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            raise LLMError(f"HTTP {e.code}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise LLMError(f"unreachable: {e}") from e

    @staticmethod
    def _content(resp: dict) -> str:
        try:
            return resp["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError("unexpected response shape") from e

    def complete_json(self, prompt: str, schema: dict, max_tokens: int = 900):
        base = {"model": self.model, "max_tokens": max_tokens, "temperature": 0,
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": prompt}]}
        try:
            resp = self._post(dict(base, response_format={
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema, "strict": True}}))
            return extract_json(self._content(resp)), self.label
        except (LLMError, ValueError):
            pass
        fallback = dict(base, messages=[base["messages"][0], {
            "role": "user",
            "content": prompt + "\n\nAnswer STRICTLY with valid JSON matching this schema, "
                                "no text around it:\n" + json.dumps(schema)}])
        resp = self._post(fallback)
        try:
            return extract_json(self._content(resp)), self.label
        except ValueError as e:
            raise LLMError(f"invalid JSON after fallback: {e}") from e


class ScriptedClient:
    """Replays answers chosen by a function of the prompt. `script` maps a key to
    an answer (a JSON-able object, or an exception instance to raise); `key_of`
    turns a prompt into a key. Unknown keys answer `default`."""

    def __init__(self, script: dict, key_of, label="scripted", default=None):
        self.script, self.key_of, self.label = script, key_of, label
        self.default = default if default is not None else {}
        self.calls = []

    def complete_json(self, prompt, schema, max_tokens=900):
        key = self.key_of(prompt)
        self.calls.append(key)
        ans = self.script.get(key, self.default)
        if isinstance(ans, Exception):
            raise ans
        return json.loads(json.dumps(ans)), self.label


_SUBJECT = re.compile(r"^SUBJECT ARTICLE #(\d+)", re.M)
_ARTICLE_A = re.compile(r"^ARTICLE A #(\d+).*?^ARTICLE B #(\d+)", re.M | re.S)
_CLUSTER = re.compile(r"^#(\d+) \"", re.M)


def prompt_key(prompt: str) -> str:
    """Key used by the bundled example script:
    ``links:<subject>``, ``reeval:<a>-<b>`` or ``route:<sorted ids>``."""
    m = _SUBJECT.search(prompt)
    if m:
        return f"links:{m.group(1)}"
    m = _ARTICLE_A.search(prompt)
    if m:
        return f"reeval:{m.group(1)}-{m.group(2)}"
    ids = sorted({int(x) for x in _CLUSTER.findall(prompt)})
    return "route:" + ",".join(map(str, ids))


def load_script(path: str, label: str = "scripted") -> ScriptedClient:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return ScriptedClient(data.get("answers") or {}, prompt_key,
                          label=data.get("label") or label, default=data.get("default"))
