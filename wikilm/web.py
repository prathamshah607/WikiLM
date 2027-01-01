"""Shared HTTP client for Wikimedia APIs and SPARQL endpoints: throttling, retries and a small cache."""
import asyncio
import json
import os
import time

import httpx

WDQS = "https://query.wikidata.org/sparql"
# QLever's public Wikidata endpoint follows live edits and is far faster on joins. Empty disables it.
QLEVER = os.getenv("QLEVER_URL", "https://qlever.dev/api/wikidata").strip()

# Wikimedia rejects clients whose User-Agent has no contact URL or email, and gives
# anonymous scripts tight rate limits. A personal OAuth 2 token (api.wikimedia.org)
# raises them: https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits
CONTACT = os.getenv("WIKIMEDIA_CONTACT", "").strip() or "https://localhost"
TOKEN = os.getenv("WIKIMEDIA_TOKEN", "").strip()
HTTP = httpx.AsyncClient(
    headers={"User-Agent": f"WikiLM/2.0 ({CONTACT})", "Accept-Encoding": "gzip"},
    timeout=httpx.Timeout(25, connect=8), follow_redirects=True,
)


WIKIMEDIA = (".wikidata.org", ".wikipedia.org", ".wikimedia.org", ".wmcloud.org")


async def _identify(request: httpx.Request) -> None:
    """The contact address and personal token are for Wikimedia only, never for third-party endpoints."""
    if not request.url.host.endswith(WIKIMEDIA):
        request.headers["User-Agent"] = "WikiLM/2.0"
    elif TOKEN and not request.url.host.endswith(".wmcloud.org"):
        request.headers["Authorization"] = f"Bearer {TOKEN}"


HTTP.event_hooks["request"].append(_identify)
_slots: dict[str, asyncio.Semaphore] = {}
_cache: dict[str, tuple[float, object]] = {}


_cooling: dict[str, float] = {}         # host -> time it asked us to stay away until


class ToolError(Exception):
    pass


def cooling(url: str) -> float:
    """Seconds left before `url`'s host accepts requests again."""
    return max(0.0, _cooling.get(httpx.URL(url).host, 0) - time.time())


THROTTLE_CODES = {"maxlag", "ratelimited", "cirrussearch-too-busy-error"}


async def get(url: str, params: dict, ttl: int = 3600, timeout: float | None = None, tries: int = 3) -> dict:
    """Cached request. SPARQL goes by POST, because plans over saved sets can outgrow a URL."""
    sparql = url in (WDQS, QLEVER)
    key = url + json.dumps(params, sort_keys=True)
    hit = _cache.get(key)
    if hit and hit[0] > time.time():
        return hit[1]
    host = httpx.URL(url).host
    if url.endswith("api.php"):
        params = {**params, "format": "json", "formatversion": 2}
        # maxlag is meant for bots that edit. Wikidata folds query-service lag into it (often >5 s),
        # which would refuse harmless reads, so only Commons searches send it.
        if host == "commons.wikimedia.org" and params.get("list") != "search" and "generator" in params:
            params["maxlag"] = 5
    if url == QLEVER and cooling(url) > 2:
        raise ToolError(f"{host} is rate limited for another {cooling(url):.0f}s")
    # Commons search allows few concurrent anonymous requests per client: one at a time there
    async with _slots.setdefault(host, asyncio.Semaphore({"commons.wikimedia.org": 1, "qlever.dev": 2}.get(host, 2))):
        for attempt in range(tries):
            if sparql:
                r = await HTTP.post(url, data=params, timeout=timeout or 65,
                                    headers={"Accept": "application/sparql-results+json"})
            else:
                r = await HTTP.get(url, params=params)
            error = None
            throttled = r.status_code in (429, 503)
            if r.status_code < 400:
                data = r.json()
                error = data.get("error") if isinstance(data, dict) else None
                throttled = bool(error) and error.get("code") in THROTTLE_CODES
            if throttled and url == QLEVER:
                # QLever budgets query time per client. Honour the pause; the caller moves to WDQS meanwhile.
                after = r.headers.get("Retry-After", "")
                wait = float(after) if after.isdigit() else 30
                _cooling[host] = time.time() + wait
                if wait > 2 or attempt == tries - 1:
                    break
                await asyncio.sleep(wait)
                continue
            if (throttled or r.status_code in (502, 504)) and attempt < tries - 1:
                # Honour Retry-After; otherwise Wikimedia asks for >= 5 s when throttling.
                after = r.headers.get("Retry-After", "")
                wait = float(after) if after.isdigit() else (5 * 2 ** attempt if throttled else 1 + attempt)
                await asyncio.sleep(min(wait, 12))
                continue
            break
    if r.status_code >= 400:
        detail = r.text if sparql else ""
        raise ToolError(f"{host} returned HTTP {r.status_code}. {detail}".strip())
    if error:
        raise ToolError(error.get("info", "API error"))
    if len(_cache) > 2000:
        _cache.clear()
    _cache[key] = (time.time() + ttl, data)
    return data
