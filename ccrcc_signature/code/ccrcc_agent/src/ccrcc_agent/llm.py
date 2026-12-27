"""One chat model through LangChain. OpenRouter (provider pinned, fallback routing off) or Groq.
Optional settings in .env:
  LLM_MAX_TOKENS  reply cap per call (default 200)
  LLM_OTPM        output-tokens-per-minute limit of your plan; calls are paced so the cap never exceeds it
  LLM_NO_THINK    1 = add /no_think to each request (Qwen models that reason before answering)
A 429 rate-limit reply is waited out and retried."""
import os, re, time
from .config import model_env


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


class LLM:
    def __init__(self):
        from langchain_openai import ChatOpenAI
        e = model_env()
        self.max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "200"))
        otpm = os.environ.get("LLM_OTPM")
        self.gap = 60.0 * self.max_tokens / float(otpm) if otpm else 0.0   # seconds between calls
        self.no_think = os.environ.get("LLM_NO_THINK") == "1"
        self._last = 0.0
        kw = {"model": e["model"], "api_key": e["key"], "temperature": 0, "base_url": e["base_url"],
              "max_tokens": self.max_tokens}
        if e["backend"] == "openrouter":                    # provider pinned, fallback routing off
            kw["extra_body"] = {"provider": {"order": [e["provider"]], "allow_fallbacks": False}}
        self.m = ChatOpenAI(**kw)

    def call(self, messages):
        if self.no_think:
            messages = list(messages)
            last = messages[-1]
            messages[-1] = last.model_copy(update={"content": last.content + "\n/no_think"})
        wait = self.gap - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        t = time.time()
        for attempt in range(8):
            try:
                r = self.m.invoke(messages)
                break
            except Exception as ex:
                msg = str(ex)
                if "429" in msg or "RateLimit" in type(ex).__name__:
                    if re.search(r"per day|\bTPD\b|\bRPD\b", msg):      # a daily cap does not clear in minutes
                        raise RuntimeError("daily limit reached, rerun after it resets or switch model/provider: " + msg[:300])
                    m = re.search(r"try again in (?:(\d+)m)?\s*([\d.]+)s", msg)
                    wait = (int(m.group(1) or 0) * 60 + float(m.group(2)) + 2) if m else 20 * (attempt + 1)
                    time.sleep(min(wait, 300))
                    continue
                raise
        else:
            raise RuntimeError("rate limit did not clear after 8 tries")
        self._last = time.time()
        u = r.usage_metadata or {}
        return strip_think(r.content), {"in": u.get("input_tokens", 0), "out": u.get("output_tokens", 0),
                                        "sec": round(time.time() - t, 2)}
