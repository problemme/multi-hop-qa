"""Text generation back ends.

Controllers only need an object with:
    complete(messages: list[dict], max_new_tokens: int) -> Completion
    revision: str   (recorded in Run.model_revisions)

QwenLLM runs Qwen with Hugging Face transformers (GPU, e.g. Colab).
ScriptedLLM returns canned replies, so controllers can be tested without a GPU.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Protocol

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int


class LLM(Protocol):
    name: str
    revision: str

    def complete(self, messages: list[dict], max_new_tokens: int = 128,
                 stop: list[str] | None = None) -> Completion: ...


def cut_at_stop(text: str, stop: list[str] | None) -> str:
    """Cut text at the first stop string (backends that cannot stop early still return the same text)."""
    for s in stop or []:
        if s in text:
            text = text[:text.index(s)]
    return text


def strip_thinking(text: str) -> str:
    """Drop any <think>...</think> block (Qwen reasoning mode) and an unclosed trailing one."""
    text = _THINK.sub("", text)
    if "<think>" in text:
        text = text.split("<think>")[0]
    return text.strip()


class QwenLLM:
    """Greedy decoding with a chat template. No sampling, so runs are repeatable.

    revision should be a pinned commit hash from the Hugging Face hub (configs/pilot.yaml:
    generator_revision). If it is None the latest revision is used and the resolved commit is
    recorded, but pin it before the real evaluation.
    """

    def __init__(self, model_name: str = "Qwen/Qwen3.5-4B", revision: str | None = None,
                 dtype: str = "auto", device_map: str = "auto", enable_thinking: bool = False):
        import torch  # imported here so the rest of the package works without torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model_name
        self.enable_thinking = enable_thinking
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, revision=revision, torch_dtype=dtype, device_map=device_map)
        self.model.eval()
        self._torch = torch
        # The commit actually loaded, even when revision was None.
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision or "unknown"

    def complete(self, messages: list[dict], max_new_tokens: int = 128,
                 stop: list[str] | None = None) -> Completion:
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=self.enable_thinking)  # ignored by templates without the flag
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        n_in = inputs["input_ids"].shape[1]
        with self._torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                temperature=None, top_p=None, top_k=None,
                stop_strings=stop or None, tokenizer=self.tokenizer if stop else None,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
        new = out[0, n_in:]
        text = self.tokenizer.decode(new, skip_special_tokens=True)
        return Completion(strip_thinking(cut_at_stop(text, stop)), int(n_in), int(new.shape[0]))


class OllamaLLM:
    """A model served by Ollama (native /api/chat), e.g. on the Turing cluster.

    Greedy (temperature 0, fixed seed). num_thread must match what the server was preloaded with,
    otherwise Ollama reloads the model. The context length is set on the server
    (OLLAMA_CONTEXT_LENGTH), not per request, for the same reason.

    enable_thinking may also be a reasoning effort ("low", "medium", "high") for models such as gpt-oss,
    which always reason and take a level instead of on/off.

    Thinking is off by default, matching QwenLLM(enable_thinking=False). The `think` flag is sent only
    to models that report the "thinking" capability, because Ollama rejects it for other models.
    """

    def __init__(self, model: str, base_url: str = "http://127.0.0.1:11434", num_thread: int | None = None,
                 seed: int = 42, timeout: float = 300, enable_thinking: bool | str = False,
                 retry_waits: tuple[float, ...] = (5, 20, 60)):
        import json
        import time
        import urllib.request
        self._json, self._req, self._sleep = json, urllib.request, time.sleep
        self.retry_waits = retry_waits
        self.name = model
        self.base_url = base_url.rstrip("/")
        self.num_thread = num_thread
        self.seed = seed
        self.timeout = timeout
        info = self._post("/api/show", {"model": model})
        # The model's content digest identifies the exact weights, like a hub commit.
        self.revision = info.get("digest") or self._digest_from_tags(model) or "unknown"
        self.can_think = "thinking" in (info.get("capabilities") or [])
        self.enable_thinking = enable_thinking

    def _post(self, path: str, body: dict) -> dict:
        """POST with retries on server errors (HTTP 5xx), dropped connections and timeouts.

        Ollama sometimes answers 500 for one request and then recovers (MPR top_k sweep, job 80493:
        one question lost). Client errors (4xx) are not retried: the same request would fail again.
        """
        import urllib.error
        data = self._json.dumps(body).encode()
        for wait in (*self.retry_waits, None):
            req = self._req.Request(self.base_url + path, data=data,
                                    headers={"Content-Type": "application/json"})
            try:
                with self._req.urlopen(req, timeout=self.timeout) as r:
                    return self._json.loads(r.read())
            except urllib.error.HTTPError as e:
                if e.code < 500 or wait is None:
                    raise
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                if wait is None:
                    raise
            self._sleep(wait)
        raise AssertionError("unreachable")

    def _digest_from_tags(self, model: str) -> str | None:
        with self._req.urlopen(self.base_url + "/api/tags", timeout=self.timeout) as r:
            for m in self._json.loads(r.read()).get("models", []):
                if m.get("name") == model or m.get("model") == model:
                    return m.get("digest")
        return None

    def complete(self, messages: list[dict], max_new_tokens: int = 128,
                 stop: list[str] | None = None) -> Completion:
        options = {"temperature": 0, "seed": self.seed, "num_predict": max_new_tokens}
        if self.num_thread:
            options["num_thread"] = self.num_thread
        if stop:
            options["stop"] = stop
        body = {"model": self.name, "messages": messages, "stream": False, "keep_alive": -1,
                "options": options}
        if self.can_think:
            body["think"] = self.enable_thinking
        out = self._post("/api/chat", body)
        return Completion(strip_thinking(cut_at_stop(out["message"]["content"], stop)),
                          int(out.get("prompt_eval_count", 0)), int(out.get("eval_count", 0)))


class ScriptedLLM:
    """Returns replies from a list (or a function of the messages), for tests and dry runs.

    Token counts are whitespace word counts, which is enough to test the bookkeeping.
    """

    def __init__(self, replies: list[str] | Callable[[list[dict]], str], name: str = "scripted"):
        self.name = name
        self.revision = "scripted"
        self._replies = replies
        self.calls: list[list[dict]] = []

    def complete(self, messages: list[dict], max_new_tokens: int = 128,
                 stop: list[str] | None = None) -> Completion:
        self.calls.append(messages)
        if callable(self._replies):
            text = self._replies(messages)
        else:
            if not self._replies:
                raise RuntimeError("ScriptedLLM ran out of replies")
            text = self._replies.pop(0)
        text = cut_at_stop(text, stop)
        n_in = sum(len(m["content"].split()) for m in messages)
        return Completion(strip_thinking(text), n_in, len(text.split()))
