"""Token budgeting for Groq: estimate sizes, shrink tool results to fit, and track rate limits.

Groq rejects any request larger than the model's tokens-per-minute (TPM) limit, so the usable
context is min(model context, TPM). On free keys that is ~8k tokens, not 131k.
"""
import json
import re
import time

CHARS_PER_TOKEN = 3.2       # conservative for JSON-heavy text


def tokens(obj) -> int:
    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    return int(len(text) / CHARS_PER_TOKEN) + 4


# progressively harsher (max list/dict items, max string chars) settings
LEVELS = [(None, None), (60, 1500), (40, 700), (25, 400), (15, 250), (10, 150), (6, 100), (4, 70), (2, 50)]


def _shrink(o, n, m):
    if isinstance(o, str):
        return o if m is None or len(o) <= m else o[:m] + "…"
    if isinstance(o, list):
        out = [_shrink(x, n, m) for x in (o if n is None else o[:n])]
        if n is not None and len(o) > n:
            out.append(f"…{len(o) - n} more")
        return out
    if isinstance(o, dict):
        items = list(o.items())
        keep = items if n is None else items[:max(n, 6)]
        out = {k: _shrink(v, n, m) for k, v in keep}
        if len(keep) < len(items):
            out["…"] = f"{len(items) - len(keep)} more keys omitted"
        return out
    return o


def fit(obj, max_tokens: int) -> str:
    """JSON for `obj` within `max_tokens`, trimming lists and strings rather than cutting mid-JSON."""
    for n, m in LEVELS:
        text = json.dumps(_shrink(obj, n, m), ensure_ascii=False)
        if tokens(text) <= max_tokens:
            return text + (" [trimmed to fit the context budget; ask for less to see more]" if n else "")
    return text[: int(max_tokens * CHARS_PER_TOKEN)] + "…[cut]"


def _seconds(value: str | None) -> float:
    """Groq reset values look like '59.1s', '577ms' or '11h2m24s'."""
    if not value:
        return 0.0
    total = 0.0
    for num, unit in re.findall(r"([\d.]+)(ms|h|m|s)", value):
        total += float(num) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return total


class Limits:
    """Last-seen rate-limit headers per model."""

    def __init__(self, default_tpm: int):
        self.default_tpm = default_tpm
        self.state: dict[str, dict] = {}

    def update(self, model: str, headers) -> None:
        def num(k):
            v = headers.get(k)
            return int(v) if v and v.isdigit() else None
        now = time.monotonic()
        self.state[model] = {
            "tpm": num("x-ratelimit-limit-tokens"), "tokens_left": num("x-ratelimit-remaining-tokens"),
            "tokens_reset": now + _seconds(headers.get("x-ratelimit-reset-tokens")),
            "requests_left": num("x-ratelimit-remaining-requests"),
            "requests_reset": _seconds(headers.get("x-ratelimit-reset-requests")),
        }

    def tpm(self, model: str) -> int:
        return (self.state.get(model) or {}).get("tpm") or self.default_tpm

    def wait_for(self, model: str, need: int) -> float:
        """Seconds to wait before a request of `need` tokens fits this minute's remaining budget."""
        s = self.state.get(model)
        if not s or s["tokens_left"] is None or s["tokens_left"] >= need:
            return 0.0
        return max(0.0, s["tokens_reset"] - time.monotonic())

    def requests_left(self, model: str) -> int | None:
        return (self.state.get(model) or {}).get("requests_left")

    def block(self, model: str, seconds: float) -> None:
        """Take a model out of rotation, e.g. after a tokens- or requests-per-day 429."""
        self.state.setdefault(model, {"tpm": None, "tokens_left": None, "tokens_reset": 0,
                                      "requests_left": None, "requests_reset": 0})
        self.state[model]["blocked_until"] = time.monotonic() + seconds

    def available(self, model: str) -> bool:
        s = self.state.get(model) or {}
        return s.get("blocked_until", 0) < time.monotonic() and s.get("requests_left") != 0
