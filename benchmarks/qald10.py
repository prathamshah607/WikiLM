"""Run WikiLM on a random sample of QALD-10 (https://github.com/KGQA/QALD_10), a question set over Wikidata.

    python -m benchmarks.qald10 run --n 50 --data qald_10.json     # answers, resumable
    python -m benchmarks.qald10 baseline                          # the same questions, model alone, no tools
    python -m benchmarks.qald10 score

Gold answers are refreshed by running each gold SPARQL query today, because Wikidata changes. An answer is
"correct" when it contains every gold answer, "partial" when it contains some. Automatic matching misreads
some answers, so `review.json` can override a verdict, with a reason.
"""
import argparse
import asyncio
import json
from pathlib import Path
import random
import re
import time

from wikilm import engine, server, tools
from wikilm.properties import norm
from wikilm.web import ToolError

OUT = Path(__file__).parent / "results"
SEED = 10


def load(path: str, n: int) -> list[dict]:
    rows = []
    for q in json.loads(Path(path).read_text())["questions"]:
        text = next(x["string"] for x in q["question"] if x["language"] == "en")
        rows.append({"id": str(q["id"]), "question": text, "sparql": q["query"]["sparql"], "stored": values(q["answers"][0])})
    return random.Random(SEED).sample(rows, n)


def values(data: dict) -> list[str]:
    if "boolean" in data:
        return ["yes" if data["boolean"] else "no"]
    return list(dict.fromkeys(engine.cell(v) for b in data.get("results", {}).get("bindings", []) for v in b.values()))


async def names(ids: list[str]) -> dict[str, list[str]]:
    out = {}
    for i in range(0, len(ids), 50):
        data = await tools.get(tools.WIKIDATA, {"action": "wbgetentities", "ids": "|".join(ids[i:i + 50]),
                                                "props": "labels|aliases", "languages": "en|mul"})
        for q, e in data.get("entities", {}).items():
            out[q] = [v["value"] for v in e.get("labels", {}).values()] + \
                     [a["value"] for v in e.get("aliases", {}).values() for a in v]
    return out


async def one(q: dict) -> dict:
    try:
        gold = values((await engine.execute(q["sparql"]))[0])
    except (ToolError, server.tools.httpx.HTTPError, ValueError):
        gold = []
    gold = gold or q["stored"]
    for attempt in range(6):
        start, answer, calls, error, usage = time.time(), "", [], None, {}
        async for raw in server.run_turn([{"role": "user", "content": q["question"]}]):
            e = json.loads(raw[6:])
            if e["t"] == "text":
                answer += e["v"]
            elif e["t"] == "aside":
                answer = ""
            elif e["t"] == "tool":
                calls.append({"tool": e["name"], "args": e["args"]})
            elif e["t"] == "tool_done":
                next(c for c in calls if "summary" not in c)["summary"] = e["summary"][:200]
            elif e["t"] == "error":
                error = e["v"]
            elif e["t"] == "usage":
                usage = e
        if not error or "per-minute" not in error and "rate limit" not in error.lower():
            break
        await asyncio.sleep(40)              # out of quota, not out of ideas: ask again
    return {"id": q["id"], "question": q["question"], "gold": gold, "stored": q["stored"], "answer": answer, "error": error,
            "seconds": round(time.time() - start, 1), "tokens": usage.get("tokens"), "calls": calls}


async def run(args) -> None:
    OUT.mkdir(exist_ok=True)
    path = OUT / "answers.jsonl"
    done = {json.loads(x)["id"] for x in path.read_text().splitlines()} if path.exists() else set()
    todo = [q for q in load(args.data, args.n) if q["id"] not in done]
    gate = asyncio.Semaphore(args.parallel)

    async def job(q):
        async with gate:
            r = await one(q)
        if r["error"] and "daily limit" in r["error"]:
            print("not saved, no quota:", q["question"][:80], flush=True)      # the next run picks it up
            return
        ids = [g for g in r["gold"] if re.fullmatch(r"Q\d+", g)]
        r["names"] = await names(ids) if ids else {}
        with path.open("a") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{verdict(r):8} {r['seconds']:5.0f}s {r['question'][:80]}", r["error"] or "", flush=True)
    await asyncio.gather(*(job(q) for q in todo))


async def baseline(args) -> None:
    """Ten questions per request, to save quota."""
    rows = [json.loads(x) for x in (OUT / "answers.jsonl").read_text().splitlines()] if not args.data else load(args.data, args.n)
    out = {}
    for i in range(0, len(rows), 10):
        part = rows[i:i + 10]
        r = await server.groq.chat.completions.create(model=args.model, temperature=0.2, max_completion_tokens=4000, messages=[{"role": "user", "content":
                "Answer each question from your own knowledge, in a short phrase (full lists where asked). Always give your best "
                "answer. Reply with one line per question: number, tab, answer.\n" +
                "\n".join(f"{j}. {q['question']}" for j, q in enumerate(part))}])
        for line in re.sub(r"(?s)<think>.*?</think>", "", r.choices[0].message.content).splitlines():
            if m := re.match(r"\s*(\d+)[.\t: ]+(.*)", line):
                if int(m[1]) < len(part):
                    out[part[int(m[1])]["id"]] = m[2]
        print(len(out), "answered", flush=True)
        await asyncio.sleep(35)
    (OUT / "baseline.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


def found(gold: str, answer: str, known: dict) -> bool:
    text = norm(answer)
    if re.fullmatch(r"Q\d+", gold):
        return bool(re.search(rf"\b{gold}\b", answer)) or any(
            re.search(rf"(?<!\w){re.escape(norm(n))}(?!\w)", text) for n in known.get(gold, []) if len(n) > 1)
    if gold in ("yes", "no"):
        m = re.search(r"\b(yes|no|not|n't|never)\b", text[:250])
        return bool(m) and (m[1] == "yes") == (gold == "yes")
    if m := re.match(r"(-?\d+)-(\d\d)-(\d\d)", gold):
        month = time.strftime("%B", (2000, int(m[2]), 1, 0, 0, 0, 0, 1, 0)).lower()
        flat = text.replace("‑", "-").replace("–", "-")
        return m[0] in flat or m[1] in flat and (month in flat and re.search(rf"\b0?{int(m[3])}\b", flat) is not None
                                                 or m[2] + m[3] == "0101")
    try:
        want = float(gold)
    except ValueError:
        return norm(gold) in text
    nums = [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*\.?\d*", re.sub(r"[\u202f\u00a0](?=\d)", "", answer))]
    return any(abs(x - want) <= 0.01 * abs(want) if want % 1 or abs(want) > 1000 else x == want for x in nums)


def verdict(r: dict, answer: str | None = None) -> str:
    answer = r["answer"] if answer is None else answer
    if not r["gold"]:
        return "no gold"
    hits = sum(found(g, answer, r.get("names", {})) for g in r["gold"])
    return "correct" if hits == len(r["gold"]) else "partial" if hits else "wrong"


def score(args) -> None:
    rows = [json.loads(x) for x in (OUT / "answers.jsonl").read_text().splitlines()]
    review = json.loads((OUT / "review.json").read_text()) if (OUT / "review.json").exists() else {}
    base = json.loads((OUT / "baseline.json").read_text()) if (OUT / "baseline.json").exists() else {}
    for name, judge in (("WikiLM", lambda r: review.get("wikilm", {}).get(r["id"], [verdict(r)])[0]),
                        ("Model alone", lambda r: review.get("baseline", {}).get(r["id"], [verdict(r, base.get(r["id"], ""))])[0])):
        if name == "Model alone" and not base:
            continue
        got = [judge(r) for r in rows]
        print(name, {v: got.count(v) for v in sorted(set(got))}, f"of {len(got)}")
    secs = sorted(r["seconds"] for r in rows)
    print("median seconds", secs[len(secs) // 2])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "baseline", "score"])
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--data", default="")
    p.add_argument("--model", default=server.MODELS[0], help="model for the baseline")
    p.add_argument("--parallel", type=int, default=3)
    a = p.parse_args()
    score(a) if a.command == "score" else asyncio.run({"run": run, "baseline": baseline}[a.command](a))
