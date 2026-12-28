"""WikiChat: a Groq model answering questions from Wikidata, Wikipedia and Wikimedia Commons."""
import asyncio
from datetime import date
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from fastapi import FastAPI, HTTPException                                  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse                # noqa: E402
from groq import APIError, APIStatusError, AsyncGroq, RateLimitError         # noqa: E402
from pydantic import BaseModel, Field                                        # noqa: E402

from . import tools                                                          # noqa: E402
from .budget import Limits, fit, tokens                                      # noqa: E402

def _models(var: str, default: str) -> list[str]:
    return [m.strip() for m in os.getenv(var, default).split(",") if m.strip()]


# Groq rate-limits each model separately, so chain them: each step uses the best model with budget left.
# Later models get a tighter context. The weakest models are reserved for compressing tool output.
MODELS = _models("GROQ_MODELS", "openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b")
COMPRESSORS = _models("GROQ_COMPRESS_MODELS", "openai/gpt-oss-20b,allam-2-7b")
TIER_SCALE = (1.0, 0.75, 0.5)                                # share of TOOL_TOKENS per chain position
MODEL_CONTEXT = {"allam-2-7b": 4096}                         # windows smaller than GROQ_CONTEXT_TOKENS
NO_COMPRESS = {"sparql_examples", "find_property",           # local results whose exact text matters
               "search_commons"}                             # already slim; its notes must survive
CONTEXT = int(os.getenv("GROQ_CONTEXT_TOKENS", "131072"))   # model window; the TPM limit usually binds first
DEFAULT_TPM = int(os.getenv("GROQ_TPM", "8000"))             # used until Groq's headers report the real one
MAX_OUTPUT = int(os.getenv("GROQ_MAX_OUTPUT", "1800"))       # includes gpt-oss reasoning tokens
TOOL_TOKENS = int(os.getenv("TOOL_RESULT_TOKENS", "900"))    # cap for the newest tool result
OLD_TOOL_TOKENS = 250                                        # older results in the same turn get squeezed to this
REASONING = os.getenv("GROQ_REASONING", "medium")
MAX_STEPS = int(os.getenv("MAX_TOOL_STEPS", "4"))            # each step is one Groq request (daily request caps!)
MAX_WAIT = 65                                                # longest we wait for a per-minute window to reset
STATIC = Path(__file__).parent / "static"

SYSTEM = """You answer questions from Wikidata, Wikipedia and Wikimedia Commons using tools. Today is TODAY.

Grounding: base facts only on tool results; if they don't settle something, say so. Cite inline as markdown links to
the Wikidata item, Wikipedia URL or Commons page returned. Never use 【…】 style citations. Mention qualifiers and conflicts.

Plan first: list each part of the question and the tool each part needs, then answer every part. You have at most
4 tool rounds, so batch independent calls into one round.
- A SPARQL result without a `warning` or `hint` is final. Don't rerun variations of it; move on or answer.
- Rankings and top-N ("longest", "largest", "top 5"): after the SPARQL list, check it once with wikipedia using
  `find` set to the candidate names plus one or two well-known ones that might be missing. Wikidata often lacks
  some items. Use the corrected list and say briefly which source each value came from.
- Cite each item as a link to its Wikidata page (https://www.wikidata.org/wiki/Q…) or Wikipedia URL, not the query service.
Tools, cheapest first. Each non-local call costs budget, so stop once you have enough.
- find_property and sparql_examples are local and free. Never guess IDs: properties via find_property, items via search_wikidata.
- Facts about one item: get_wikidata_entity with `properties`. Lists, counts, rankings, joins: run_sparql (adapt a sparql_examples pattern).
- Explanations, history, "why/how": wikipedia. One call finds and opens an article (approximate titles work); then fetch sections by number.
- Wikidata coverage is uneven. If a query returns suspiciously few rows, read the Wikipedia article or list instead of retrying variants.
- Media: you CAN show images. Calling search_commons displays them to the user as a credited gallery, so never
  say you can't show images and don't paste image URLs. Use a text query (e.g. "Eiffel Tower night"), add
  depicts=[QID] for precision, and for several subjects ("images of all of them") pass subjects=[names] in ONE call.
- Only add filters (license, quality, size, dates) the user asked for.
- Several entities (from a list, a table, "each of them"): resolve them in one search_wikidata(queries=[...]) call,
  or skip IDs entirely when names are enough (images, Wikipedia). Use the [Entities: …] notes from earlier answers
  instead of searching again.
  If Commons is busy, use the item's P18 file names as files=[...].

SPARQL: prefixes are predefined. Labels: SERVICE wikibase:label { bd:serviceParam wikibase:language "en,mul". }.
wdt: gives the best value only; p:/ps:/pq: give qualifiers and history. Common: P31 instance of, P279 subclass of,
P17 country, P131 located in, P30 continent, P625 coordinates, P1082 population, P2046 area, P2043 length,
P2048 height, P569/P570 birth/death date, P19 birthplace, P106 occupation, P166 award, P50 author, P577 published,
P585 point in time, P580/P582 start/end. Classes: Q5 human, Q6256 country, Q515 city, Q4022 river, Q11424 film.
Items rarely carry P30: for "in Africa/Europe/…" go via country: ?c wdt:P30 wd:Q15. ?x wdt:P17 ?c. (use DISTINCT).
Check the ids_in_query legend in each SPARQL result to confirm you used the right properties.
Start from the smallest set, always LIMIT, avoid unbounded P279* and regex over big sets.

Style: answer first, then the key supporting detail. Be concise; use tables for lists. Match the user's language."""
SYSTEM = SYSTEM.replace("TODAY", f"{date.today():%Y-%m-%d}")
FINAL_SYSTEM = """Write the final answer from the research results provided. You cannot call tools or functions.
Lead with the answer: give everything the results support, in a table when asked. Cite with markdown links to
the URLs in the results. If something is missing, add at most one short sentence saying what. Never describe the
research process, the queries or their errors. Be concise and match the user's language."""
FIXED_TOKENS = tokens(SYSTEM) + tokens(tools.SCHEMAS) + 50

app = FastAPI(title="WikiChat")
groq = AsyncGroq(api_key=os.getenv("GROQ_API_KEY") or None, max_retries=0, timeout=90)
limits = Limits(DEFAULT_TPM)


class Message(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=40000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=60)


def sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def budget(model: str, max_out: int) -> int:
    """Prompt tokens one request may use: window or TPM, whichever is smaller, minus output room."""
    return min(MODEL_CONTEXT.get(model, CONTEXT), limits.tpm(model)) - max_out - 200


COMPRESS_SYSTEM = """You condense tool output for another model. Keep only what helps answer the question.
Copy every relevant ID (Q…/P…), number, date, URL, title and name exactly. Do not answer the question or add
commentary. Output compact plain text."""


async def compress(question: str, name: str, result) -> str | None:
    """Query-focused compression of a large tool result by a reserved small model. Never waits:
    if no compressor has budget right now, the caller falls back to mechanical trimming."""
    for model in COMPRESSORS:
        if not limits.available(model):
            continue
        payload = fit(result, budget(model, 500) - tokens(COMPRESS_SYSTEM) - tokens(question) - 100)
        msgs = [{"role": "system", "content": COMPRESS_SYSTEM},
                {"role": "user", "content": f"Question: {question}\n\nOutput of {name}:\n{payload}"}]
        if limits.wait_for(model, tokens(msgs) + 500):
            continue
        try:
            raw = await groq.chat.completions.with_raw_response.create(
                model=model, messages=msgs, max_completion_tokens=500, temperature=0,
                **({"reasoning_effort": "low"} if model.startswith("openai/gpt-oss") else {}))
            limits.update(model, raw.headers)
            text = ((await raw.parse()).choices[0].message.content or "").strip()
        except RateLimitError as e:
            limits.update(model, e.response.headers)
            if "per day" in str(e):
                limits.block(model, 3600)
            continue
        except APIError:
            continue
        if text:
            return f"[condensed for this question by {model}; ask again for specific fields if needed]\n{text}"
    return None


def for_model(name: str, result):
    """What the model sees. The gallery gets the full records; the model needs no thumbnails."""
    slim = ("subject", "file", "page", "caption", "author", "license")
    if name == "search_commons" and isinstance(result, dict) and "results" in result:
        shown = len(result["results"])
        return {"displayed": f"These {shown} files are now shown to the user as a gallery with titles, authors and "
                             "licenses. Don't search again or paste image links. If images were the request, reply in "
                             "one or two sentences and don't restate licenses." if shown else
                             "Nothing found; try a simpler text query.",
                **{k: v for k, v in result.items() if k != "results"},
                "results": [{k: (r[k][:90] if isinstance(r[k], str) else r[k]) for k in slim if k in r}
                            for r in result["results"]]}
    if name == "commons_file_details" and isinstance(result, dict):
        return {k: v for k, v in result.items() if k not in ("thumb", "license_url", "width", "height")}
    return result


def summarize(name: str, result) -> str:
    if isinstance(result, dict) and "error" in result:
        return result["error"]
    if isinstance(result, dict) and "note" in result and "result" in result:
        return "repeated call"
    if name == "search_commons":
        if "per_subject" in result:
            return f"{len(result['results'])} files for {len(result['per_subject'])} subjects"
        hits = result.get("total_hits")
        return f"{len(result['results'])} files" + (f" of {hits:,}" if hits else "")
    if name == "run_sparql":
        return f"{result.get('total_rows', 0)} rows" if "rows" in result else str(result.get("boolean"))
    if name == "wikipedia":
        return f"{result['title']} § {result['section']}"
    if name == "get_wikidata_entity":
        return f"{result['label']} ({result['id']})"
    if name == "search_commons" and "per_subject" in result:
        return f"{len(result['results'])} files for {len(result['per_subject'])} subjects"
    if isinstance(result, dict) and name == "search_wikidata":
        return f"{len(result)} names resolved"
    return f"{len(result)} results" if isinstance(result, list) else "done"


def harvest(name: str, result, into: dict) -> None:
    """Collect (QID -> label) pairs a tool returned, for the [Entities: …] note carried to later turns."""
    def add(q, label):
        if isinstance(q, str) and re.fullmatch(r"Q\d+", q) and label and not re.fullmatch(r"Q\d+", str(label)):
            into.setdefault(q, str(label))
    if name == "get_wikidata_entity" and isinstance(result, dict):
        add(result.get("id"), result.get("label"))
    elif name == "search_wikidata":
        # top hit only (lower hits are often other senses), keyed by the name the model searched for
        groups = result.items() if isinstance(result, dict) else [(None, result)]
        for asked, g in groups:
            if isinstance(g, list) and g:
                add(g[0].get("id"), g[0].get("label"))
                if asked:
                    into.setdefault("alias:" + g[0]["id"], asked)
    elif name == "run_sparql" and isinstance(result, dict) and "rows" in result:
        cols = result["columns"]
        for c in cols:
            if c + "Label" in cols:
                i, j = cols.index(c), cols.index(c + "Label")
                for row in result["rows"]:
                    add(row[i], row[j])


def memo(entities: dict, answer: str) -> str:
    """Only entities the answer actually mentions, to keep the note small."""
    low = answer.lower()
    keep = [f"{label}={q}" for q, label in entities.items() if not q.startswith("alias:")
            and (label.lower() in low or entities.get("alias:" + q, "\0").lower() in low)]
    return ", ".join(keep[:25])


class Turn:
    """One user turn: prior conversation plus this turn's tool exchange, kept within budget."""

    def __init__(self, history: list[dict]):
        self.history = history          # prior user/assistant text, oldest first; last item is the question
        self.steps: list[dict] = []     # assistant tool-call messages and tool results, in order
        self.raw: dict[str, tuple] = {}  # tool_call_id -> (name, args, model-facing result)
        self.correction: str | None = None  # Groq's reason for rejecting the model's last tool call

    def add_calls(self, text: str, calls: list[dict]):
        self.steps.append({"role": "assistant", "content": text or None, "tool_calls": [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["args"] or "{}"}}
            for c in calls]})

    def add_result(self, call: dict, result, condensed: str | None = None):
        self.raw[call["id"]] = (call["name"], call["args"], condensed or for_model(call["name"], result))
        self.steps.append({"role": "tool", "tool_call_id": call["id"], "content": ""})

    def messages(self, limit: int, scale: float = 1.0) -> list[dict]:
        """Newest tool results get TOOL_TOKENS and older ones less. Prior turns are dropped oldest first,
        then everything is squeezed further until the request fits `limit`."""
        last_batch = {m["tool_call_id"] for m in self.steps[self._last_assistant():] if m["role"] == "tool"}
        top, old = int(TOOL_TOKENS * scale), int(OLD_TOOL_TOKENS * scale)
        for newest, older in ((top, old), (top // 2, old // 2), (200, 50)):
            steps = [{**m, "content": fit(self.raw[m["tool_call_id"]][2],
                                          newest if m["tool_call_id"] in last_batch else older)}
                     if m["role"] == "tool" else m for m in self.steps]
            history = list(self.history)
            while True:
                msgs = [{"role": "system", "content": SYSTEM}, *history, *steps,
                        *([{"role": "system", "content": self.correction}] if self.correction else [])]
                if FIXED_TOKENS - tokens(SYSTEM) + tokens(msgs) <= limit or len(history) <= 1:
                    break
                history.pop(0)          # forget the oldest prior message
            if FIXED_TOKENS - tokens(SYSTEM) + tokens(msgs) <= limit:
                return msgs
            self.history = [{**m, "content": m["content"][-2000:]} for m in self.history]
        return msgs

    def _last_assistant(self) -> int:
        return max((i for i, m in enumerate(self.steps) if m["role"] == "assistant"), default=0)

    def final_messages(self, limit: int) -> list[dict]:
        """Budget spent: restate findings as plain text. With tool calls in the history, gpt-oss tries
        to call tools even when none are offered."""
        room = limit - tokens(FINAL_SYSTEM) - tokens(self.history[-1]["content"]) - 200
        per = max(150, room // max(1, len(self.raw)))
        findings = "\n\n".join(f"### {name} {args}\n{fit(result, per)}" for name, args, result in self.raw.values())
        return [{"role": "system", "content": FINAL_SYSTEM}, *self.history[-3:-1],
                {"role": "user", "content": f"{self.history[-1]['content']}\n\nResearch results:\n\n{findings}\n\n"
                                            "No more tools are available. Answer now from these results."}]


def pick(turn: Turn, final: bool, max_out: int):
    """Best model in the chain that can take this step now; else the one that frees up soonest."""
    best = None
    for i, model in enumerate(MODELS):
        if not limits.available(model):
            continue
        limit = budget(model, max_out)
        msgs = turn.final_messages(limit) if final else turn.messages(limit, TIER_SCALE[min(i, len(TIER_SCALE) - 1)])
        need = tokens(msgs) + (0 if final else tokens(tools.SCHEMAS))
        wait = limits.wait_for(model, need)
        if not wait:
            return model, msgs, 0.0
        if best is None or wait < best[2]:
            best = (model, msgs, wait)
    return best


async def run_turn(history: list[dict]):
    turn = Turn(history)
    question = history[-1]["content"][-1500:]
    seen: dict[str, object] = {}
    entities: dict[str, str] = {}
    answer = ""
    used = {"prompt": 0, "completion": 0}
    step, attempts, max_out, model = 0, 0, MAX_OUTPUT, MODELS[0]
    while step <= MAX_STEPS:
        final = step == MAX_STEPS
        choice = pick(turn, final, max_out)
        if choice is None:
            yield sse({"t": "error", "v": "Every configured Groq model has hit its daily limit. Try again later, "
                                          "or add models to GROQ_MODELS."})
            return
        model, msgs, wait = choice
        if wait > MAX_WAIT:
            yield sse({"t": "error", "v": "Groq's per-minute token budget is used up on every model. Try again in a minute."})
            return
        if wait:
            yield sse({"t": "status", "v": f"All models are at their per-minute limit. Waiting {wait:.0f}s…"})
            await asyncio.sleep(wait + 0.5)
        if model != MODELS[0]:
            yield sse({"t": "status", "v": f"Using {model} for this step"})
        try:
            raw = await groq.chat.completions.with_raw_response.create(
                model=model, messages=msgs, stream=True, temperature=0.2, max_completion_tokens=max_out,
                **({} if final else {"tools": tools.SCHEMAS}),
                **({"reasoning_effort": REASONING} if model.startswith("openai/gpt-oss") else {}))
            limits.update(model, raw.headers)
            stream = await raw.parse()
            text, calls = "", {}
            async for chunk in stream:
                usage = getattr(getattr(chunk, "x_groq", None), "usage", None)
                if usage:
                    used["prompt"] += usage.prompt_tokens
                    used["completion"] += usage.completion_tokens
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    text += delta.content
                    answer += delta.content
                    yield sse({"t": "text", "v": delta.content})
                for tc in delta.tool_calls or []:
                    c = calls.setdefault(tc.index, {"id": "", "name": "", "args": ""})
                    c["id"] = tc.id or c["id"]
                    if tc.function:
                        c["name"] += tc.function.name or ""
                        c["args"] += tc.function.arguments or ""
        except RateLimitError as e:
            msg = str(getattr(e, "message", e))
            limits.update(model, e.response.headers)
            retry = float(e.response.headers.get("retry-after", "0") or 0)
            # daily caps (TPD/RPD) take the model out of rotation; per-minute ones just pause it
            limits.block(model, max(retry, 3600) if ("per day" in msg or "(RPD)" in msg or "(TPD)" in msg)
                         else (retry or 20))
            attempts += 1
            if attempts > len(MODELS) + 2:
                yield sse({"t": "error", "v": f"Groq rate limit: {msg}"})
                return
            continue
        except APIStatusError as e:
            attempts += 1
            if e.status_code == 413 and attempts <= 2:        # our estimate was low: tighten and retry
                max_out = max(600, max_out - 500)
                continue
            if e.status_code == 400 and "tool" in str(e).lower() and attempts <= 2:
                # the model produced an invalid tool call: tell it why, then let it try again
                turn.correction = f"Your last tool call was rejected: {str(getattr(e, 'message', e))[:400]}. Fix the arguments."
                continue
            yield sse({"t": "error", "v": f"Groq: {getattr(e, 'message', e)}"})
            return
        except APIError as e:
            yield sse({"t": "error", "v": f"Groq: {getattr(e, 'message', e)}"})
            return
        attempts = 0
        turn.correction = None
        if not calls:
            if text.strip() or final:
                break
            step = MAX_STEPS       # empty reply (reasoning only): go straight to the final answer step
            continue
        step += 1
        calls = list(calls.values())
        if text.strip():
            yield sse({"t": "aside"})      # UI: move this step's text out of the answer into a muted note
            answer = answer[: len(answer) - len(text)]
        turn.add_calls(text, calls)
        for c in calls:
            try:
                c["parsed"] = json.loads(c["args"] or "{}")
            except json.JSONDecodeError:
                c["parsed"] = None
            yield sse({"t": "tool", "id": c["id"], "name": c["name"], "args": c["parsed"] or c["args"]})

        async def execute(c):
            if not isinstance(c["parsed"], dict):
                return {"error": "Arguments were not a JSON object"}
            args = dict(c["parsed"])
            if c["name"] == "search_commons":          # same search with another page size is still a repeat
                args.pop("limit", None)
            if c["name"] == "run_sparql" and isinstance(args.get("query"), str):
                args["query"] = re.sub(r"\s+", " ", re.sub(r"#[^\n]*", "", args["query"])).strip().lower()
            key = c["name"] + json.dumps(args, sort_keys=True)
            if key in seen:      # models sometimes loop on an identical call
                return {"note": "You already made this exact call. Use its result or change approach.",
                        "result": seen[key]}
            seen[key] = await tools.call(c["name"], c["parsed"])
            return seen[key]

        results = await asyncio.gather(*(execute(c) for c in calls))

        async def condense(c, result):
            view = for_model(c["name"], result)
            if c["name"] in NO_COMPRESS or tokens(view) <= TOOL_TOKENS * 1.3:
                return None
            short = await compress(question, c["name"], view)
            # never let condensing lose where the data came from: citations depend on it
            source = {k: view[k] for k in ("title", "url", "id", "label", "section") if isinstance(view, dict) and k in view}
            return f"Source: {json.dumps(source, ensure_ascii=False)}\n{short}" if short and source else short

        condensed = await asyncio.gather(*(condense(c, r) for c, r in zip(calls, results)))
        for c, result, short in zip(calls, results, condensed):
            ok = not (isinstance(result, dict) and "error" in result)
            yield sse({"t": "tool_done", "id": c["id"], "ok": ok,
                       "summary": summarize(c["name"], result) + (" · condensed" if short else "")})
            if ok and c["name"] in ("search_commons", "commons_file_details") and "note" not in result:
                items = result["results"] if c["name"] == "search_commons" else [result]
                yield sse({"t": "images", "items": [
                    {k: i.get(k) for k in ("file", "page", "thumb", "kind", "caption", "title", "author",
                                           "license", "license_url")} for i in items]})
            turn.add_result(c, result, short)
            if ok:
                harvest(c["name"], result, entities)
    if note := memo(entities, answer):
        yield sse({"t": "memo", "v": note})
    yield sse({"t": "usage", "model": model, "tokens": used["prompt"] + used["completion"],
               "requests_left": {m: limits.requests_left(m) for m in MODELS}})


@app.post("/api/chat")
async def chat(req: ChatRequest):
    if not groq.api_key:
        raise HTTPException(503, "Set GROQ_API_KEY in .env")

    async def events():
        try:
            async for e in run_turn([m.model_dump() for m in req.messages]):
                yield e
        except Exception as e:     # surface anything unexpected in the chat instead of a dead stream
            yield sse({"t": "error", "v": f"{type(e).__name__}: {e}"})
        yield sse({"t": "done"})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/info")
async def info():
    return {"model": MODELS[0], "models": MODELS, "compressors": COMPRESSORS, "configured": bool(groq.api_key)}


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")
