"""SPARQL execution over two engines.

QLever runs first: joins and subclass walks that time out on the Wikidata Query Service (WDQS) take
about a second there. It lacks Blazegraph's SERVICE extensions, so the label service is rewritten to
plain SPARQL, and queries that need other extensions go straight to WDQS. Either engine covers for the other.
"""
import json
import re

import httpx

from .web import QLEVER, WDQS, ToolError, cooling, get

PREFIXES = {
    "wd": "http://www.wikidata.org/entity/", "wdt": "http://www.wikidata.org/prop/direct/",
    "wdtn": "http://www.wikidata.org/prop/direct-normalized/", "wds": "http://www.wikidata.org/entity/statement/",
    "p": "http://www.wikidata.org/prop/", "ps": "http://www.wikidata.org/prop/statement/",
    "psv": "http://www.wikidata.org/prop/statement/value/",
    "psn": "http://www.wikidata.org/prop/statement/value-normalized/",
    "pq": "http://www.wikidata.org/prop/qualifier/", "pqv": "http://www.wikidata.org/prop/qualifier/value/",
    "pqn": "http://www.wikidata.org/prop/qualifier/value-normalized/",
    "pr": "http://www.wikidata.org/prop/reference/", "prov": "http://www.w3.org/ns/prov#",
    "wikibase": "http://wikiba.se/ontology#", "bd": "http://www.bigdata.com/rdf#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#", "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "skos": "http://www.w3.org/2004/02/skos/core#", "schema": "http://schema.org/",
    "xsd": "http://www.w3.org/2001/XMLSchema#", "owl": "http://www.w3.org/2002/07/owl#",
    "geo": "http://www.opengis.net/ont/geosparql#", "geof": "http://www.opengis.net/def/function/geosparql/",
}
LABEL_SERVICE = re.compile(r"SERVICE\s+wikibase:label\s*\{([^{}]*)\}\s*\.?", re.I)
BLAZEGRAPH_ONLY = re.compile(r"wikibase:(around|box|mwapi)|\bgas:|\bhint:|\bbd:slice|\bINCLUDE\s+%|\bSERVICE\b", re.I)


def add_prefixes(query: str) -> str:
    have = {m.lower() for m in re.findall(r"\bPREFIX\s+(\w*):", query, re.I)}
    body = re.sub(r'"(?:[^"\\]|\\.)*"|<[^>\s]*>', "", query)
    used = {m for m in re.findall(r"(?<![\w?$])(\w+):(?=[\w*])", body) if m in PREFIXES}
    return "".join(f"PREFIX {p}: <{PREFIXES[p]}>\n" for p in sorted(used - have)) + query


def _label_block(var: str, suffix: str, langs: list[str]) -> str:
    pred = {"Label": "rdfs:label", "Description": "schema:description"}[suffix]
    names = [f"?{var}{suffix}_{i}" for i in range(len(langs))]
    parts = [f'OPTIONAL {{ ?{var} {pred} {n} FILTER(LANG({n}) = "{lang}") }}' for n, lang in zip(names, langs)]
    last = [f'REPLACE(STR(?{var}), "^.*/", "")'] if suffix == "Label" else []
    return " ".join(parts) + f" BIND(COALESCE({', '.join(names + last)}) AS ?{var}{suffix})"


def portable(query: str) -> str | None:
    """The query in standard SPARQL, or None when it needs a Blazegraph extension."""
    def rewrite(m):
        lang = re.search(r'wikibase:language\s+"([^"]*)"', m[1])
        langs = [x.strip() for x in (lang[1] if lang else "en").split(",")]
        langs = [x for x in langs if re.fullmatch(r"[a-z][a-z-]*", x)] or ["en"]
        if "mul" not in langs:
            langs.append("mul")
        outside = query[:m.start()] + query[m.end():]
        wanted = dict.fromkeys(re.findall(r"\?(\w+?)(Label|Description)\b", outside))
        # skip names the query binds itself, e.g. `?genre rdfs:label ?genreLabel`
        return " ".join(_label_block(v, s, langs[:4]) for v, s in wanted
                        if re.search(rf"\?{v}\b", outside)
                        and not re.search(rf"(label|description)\s+\?{v}{s}\b|AS\s+\?{v}{s}\b", outside, re.I)) + " "
    if "AltLabel" in query and LABEL_SERVICE.search(query) or re.search(r"\}\s*AS\s+%", query, re.I):
        return None
    out = LABEL_SERVICE.sub(rewrite, query)
    return None if BLAZEGRAPH_ONLY.search(out) else out


def _reason(error: Exception) -> str:
    """One readable line from an engine's error page."""
    text = str(error)
    start = text.find("{")
    if start >= 0:
        try:
            body = json.loads(text[start:])
            where = body.get("metadata") or {}
            at = f" (near '{body.get('query', '')[where['startIndex']:where['stopIndex'] + 40]}')" \
                if "startIndex" in where and "stopIndex" in where else ""
            return str(body.get("exception", ""))[:300] + at
        except (ValueError, TypeError, KeyError, AttributeError):
            pass
    if isinstance(error, httpx.TimeoutException) or "TimeoutException" in text:
        return "the query timed out; start from a smaller set"
    m = re.search(r"(?:MalformedQueryException|QueryEvaluationException|Exception):\s*([^\n]{5,300})", text)
    return m[1] if m else text[:200] or type(error).__name__


async def execute(query: str, ttl: int = 600, timeout: float = 30, probe: bool = False,
                  ordered: bool = False, patience: float = 62) -> tuple[dict, str]:
    """Run on the best engine; returns (SPARQL JSON, engine name).
    A `probe` is optional work: it runs once (a rate-limit refusal doesn't count), for `timeout` at most.
    `ordered` says the patterns are already in a good join order, which WDQS often gets wrong by itself."""
    plain = portable(query) if QLEVER else None
    runs = []
    if plain is not None and cooling(QLEVER) <= 2:
        runs.append(("QLever", QLEVER, add_prefixes(plain), timeout))
    hinted = re.sub(r"WHERE \{", 'WHERE { hint:Query hint:optimizer "None" . ', query, count=1) if ordered else query
    runs.append(("WDQS", WDQS, add_prefixes(hinted), timeout if probe else patience))
    errors = []
    for name, url, q, limit in runs:
        try:
            return await get(url, {"query": q}, ttl=ttl, timeout=limit, tries=2), name
        except (ToolError, httpx.HTTPError, ValueError) as e:
            errors.append(f"{name}: {_reason(e)}")
            if "Invalid SPARQL" in str(e) and plain == query:      # a syntax error is one everywhere
                break
            if probe and not cooling(QLEVER):                      # it ran and failed; don't pay twice
                break
    raise ToolError("SPARQL failed. " + " | ".join(errors))


def cell(b: dict | None) -> str | None:
    """Binding to short text: QIDs without the URL, whole numbers without '.0', dates without midnight."""
    if b is None:
        return None
    v = b["value"]
    if b["type"] == "uri":
        return re.sub(r"^http://www\.wikidata\.org/(entity|prop/direct)/", "", v)
    kind = b.get("datatype", "")
    if kind.endswith(("decimal", "double", "float", "integer", "int")):
        try:
            n = float(v)
            return str(int(n)) if n == int(n) and abs(n) < 1e18 else f"{n:.6g}" if abs(n) < 1e5 else f"{n:.2f}"
        except (ValueError, OverflowError):
            return v
    return re.sub(r"^\+?(-?\d+-\d\d-\d\d)T00:00:00Z$", r"\1", v)
