"""Wikidata, Wikipedia and Wikimedia Commons tools exposed to the LLM."""
import asyncio
import inspect
from html.parser import HTMLParser
import json
import os
import re
import time
from urllib.parse import unquote

import httpx

from .properties import INDEX as PROPERTIES
from .web import HTTP, WDQS as SPARQL, ToolError, _cache, get       # noqa: F401 (SPARQL: properties.build)
from . import engine, sparql_examples as cookbook
from .planner import explore_wikidata, query_wikidata

WIKIDATA = "https://www.wikidata.org/w/api.php"
COMMONS = "https://commons.wikimedia.org/w/api.php"
MAX_TEXT = 5000          # chars of Wikipedia text returned per call
MAX_VALUES = 8           # values per Wikidata property
MAX_PROPS = 45           # properties per entity unless `properties` is given
MAX_COLS = 12            # SPARQL columns returned
MAX_CELL = 160           # chars per SPARQL cell
MAX_ROWS = 60            # SPARQL rows


# ---------------------------------------------------------------- Wikidata

async def find_property(query: str, datatype: str | None = None, limit: int = 8) -> list:
    """Local lookup over every Wikidata property: no network, call it freely."""
    if not PROPERTIES.load():
        raise ToolError("Property index missing; run: python -m wikilm.properties")
    return PROPERTIES.search(query, min(limit, 20), datatype)


async def sparql_examples(task: str, limit: int = 3) -> list:
    """Local cookbook of verified Wikidata SPARQL patterns, matched to the task."""
    return cookbook.search(task, min(limit, 6)) or [{"note": "No close pattern; describe the task differently."}]


WMDE_MCP = os.getenv("WIKIDATA_MCP_URL", "https://wd-mcp.wmcloud.org/mcp").strip()
_mcp_down_until = 0.0


async def _hybrid_search(query: str, lang: str) -> list | None:
    """Wikimedia Deutschland's Wikidata MCP: hybrid keyword + vector search, so descriptions
    ("the iron tower in Paris") find items too. None means unavailable; the caller falls back."""
    global _mcp_down_until
    if not WMDE_MCP or time.time() < _mcp_down_until:
        return None
    key = f"mcp|{lang}|{query}"
    hit = _cache.get(key)
    if hit and hit[0] > time.time():
        return hit[1]
    try:
        r = await HTTP.post(WMDE_MCP, timeout=10, headers={"Accept": "application/json, text/event-stream"},
                            json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                  "params": {"name": "search_items", "arguments": {"query": query, "lang": lang}}})
        r.raise_for_status()
        msg = next((json.loads(line[5:]) for line in r.text.splitlines() if line.startswith("data:")), None) \
            if r.headers.get("content-type", "").startswith("text/event-stream") else r.json()
        result = msg["result"]
        if result.get("isError"):
            raise ValueError("tool error")
        text = "".join(c.get("text", "") for c in result.get("content", []) if c.get("type") == "text")
    except (httpx.HTTPError, ValueError, KeyError, TypeError, StopIteration):
        _mcp_down_until = time.time() + 300          # back off for 5 minutes, use the Action API meanwhile
        return None
    items = []
    for line in text.splitlines():
        m = re.match(r"\s*(Q\d+):\s*(.*?)(?:\s+—\s*(.*))?$", line)
        if m:
            items.append({"id": m[1], "label": m[2], "description": m[3] or None})
    _cache[key] = (time.time() + 3600, items)
    return items


async def search_wikidata(query: str | None = None, queries: list[str] | None = None, type: str = "item",
                          lang: str = "en", limit: int = 7):
    """One name, or many at once (`queries`): multi-entity questions then cost one tool round, not N."""
    if queries:
        names = list(dict.fromkeys(q.strip() for q in queries if q and q.strip()))[:15]
        found = await asyncio.gather(*(_search_one(q, type, lang, 3) for q in names), return_exceptions=True)
        return {q: (r if not isinstance(r, Exception) else {"error": str(r)}) for q, r in zip(names, found)}
    if not query:
        raise ToolError("Give query or queries")
    return await _search_one(query, type, lang, limit)


async def _search_one(query: str, type: str, lang: str, limit: int) -> list:
    if type == "property" and lang == "en" and PROPERTIES.load():
        return PROPERTIES.search(query, min(limit, 15))
    if type == "item":
        items = await _hybrid_search(query, lang)
        if items:
            return items[:min(limit, 15)]
    data = await get(WIKIDATA, {"action": "wbsearchentities", "search": query, "type": type,
                                "language": lang, "uselang": lang, "limit": min(limit, 15)})
    return [{"id": e["id"], "label": e.get("label"), "description": e.get("description")}
            for e in data.get("search", [])]


async def labels(ids: set[str], lang: str) -> dict[str, str]:
    out = {}
    if lang == "en" and PROPERTIES.load():
        out = {i: PROPERTIES.label(i) for i in ids if i.startswith("P") and PROPERTIES.label(i)}
    ids = sorted(set(ids) - set(out))
    for i in range(0, len(ids), 50):
        data = await get(WIKIDATA, {"action": "wbgetentities", "ids": "|".join(ids[i:i + 50]),
                                    "props": "labels", "languages": f"{lang}|en|mul"})
        for eid, e in data.get("entities", {}).items():
            lab = e.get("labels", {})
            out[eid] = (lab.get(lang) or lab.get("en") or lab.get("mul") or {}).get("value", eid)
    return out


def _refs(snak: dict, acc: set) -> None:
    acc.add(snak["property"])
    v = snak.get("datavalue", {}).get("value")
    if isinstance(v, dict):
        if "id" in v:
            acc.add(v["id"])
        unit = v.get("unit", "")
        if "/entity/" in unit:
            acc.add(unit.rsplit("/", 1)[1])


def _fmt(snak: dict, names: dict) -> str:
    if snak.get("snaktype") != "value":
        return {"somevalue": "unknown value", "novalue": "no value"}.get(snak.get("snaktype"), "?")
    dv = snak["datavalue"]
    v, t = dv["value"], dv["type"]
    if t == "wikibase-entityid":
        return f"{names.get(v['id'], v['id'])} ({v['id']})"
    if t == "time":
        precision = v.get("precision", 11)
        ts = v["time"].lstrip("+")
        bce = ts.startswith("-")
        ts = ts.lstrip("-")
        year, rest = ts.split("-", 1)
        year = str(int(year))
        s = year if precision <= 9 else f"{year}-{rest[:2]}" if precision == 10 else f"{year}-{rest[:5]}"
        if precision < 9:
            s = f"{s} (precision: {['billion years', '100M years', '10M years', 'million years', '100k years', '10k years', 'millennium', 'century', 'decade'][max(precision, 0)]})"
        return s + (" BCE" if bce else "")
    if t == "quantity":
        amount = v["amount"].lstrip("+")
        unit = v.get("unit", "1")
        return amount if unit == "1" else f"{amount} {names.get(unit.rsplit('/', 1)[1], unit)}"
    if t == "monolingualtext":
        return v["text"]
    if t == "globecoordinate":
        return f"{v['latitude']:.5f}, {v['longitude']:.5f}"
    return str(v)


async def get_wikidata_entity(id: str, properties: list[str] | None = None, lang: str = "en") -> dict:
    id = id.strip().upper()
    data = await get(WIKIDATA, {"action": "wbgetentities", "ids": id, "languages": f"{lang}|en|mul",
                                "props": "labels|descriptions|aliases|claims|sitelinks/urls",
                                "sitefilter": f"{lang}wiki|enwiki|commonswiki"})
    e = data.get("entities", {}).get(id)
    if not e or "missing" in e:
        raise ToolError(f"No Wikidata entity {id}")
    wanted = {p.strip().upper() for p in properties or []}
    claims = {}
    for pid, statements in e.get("claims", {}).items():
        if wanted and pid not in wanted:
            continue
        # External identifiers bloat the context; include them only when asked for.
        if not wanted and statements and statements[0]["mainsnak"].get("datatype") == "external-id":
            continue
        kept = [s for s in statements if s.get("rank") != "deprecated"]
        if any(s.get("rank") == "preferred" for s in kept) and len(kept) > MAX_VALUES:
            kept = [s for s in kept if s.get("rank") == "preferred"]
        claims[pid] = kept[:MAX_VALUES]
    omitted = []
    if not wanted and len(claims) > MAX_PROPS:
        omitted = list(claims)[MAX_PROPS:]
        claims = dict(list(claims.items())[:MAX_PROPS])
    ids: set[str] = set()
    for statements in claims.values():
        for s in statements:
            _refs(s["mainsnak"], ids)
            for qs in s.get("qualifiers", {}).values():
                for q in qs:
                    _refs(q, ids)
    names = await labels(ids, lang) if ids else {}
    facts = {}
    for pid, statements in claims.items():
        values = []
        for s in statements:
            v = _fmt(s["mainsnak"], names)
            quals = "; ".join(f"{names.get(q, q)}: {', '.join(_fmt(x, names) for x in qs[:3])}"
                              for q, qs in list(s.get("qualifiers", {}).items())[:4])
            values.append(v + (f" [{quals}]" if quals else "") + (" (preferred)" if s.get("rank") == "preferred"
                                                                     and len(statements) > 1 else ""))
        facts[f"{names.get(pid, pid)} ({pid})"] = values[0] if len(values) == 1 else values

    def pick(field):
        d = e.get(field, {})
        return (d.get(lang) or d.get("en") or d.get("mul") or {}).get("value")

    links = e.get("sitelinks", {})
    wiki = links.get(f"{lang}wiki") or links.get("enwiki")
    return {
        "id": id, "url": f"https://www.wikidata.org/wiki/{id}",
        "label": pick("labels"), "description": pick("descriptions"),
        "aliases": [a["value"] for a in e.get("aliases", {}).get(lang, []) + e.get("aliases", {}).get("mul", [])][:8],
        "wikipedia": wiki and {"title": wiki["title"], "url": wiki["url"]},
        "commons_category": (links.get("commonswiki") or {}).get("title"),
        "statements": facts,
        **({"omitted_properties": f"{len(omitted)} more ({', '.join(omitted[:30])}...); pass `properties` to get them"}
           if omitted else {}),
    }


def _misbound(query: str) -> str | None:
    """Catch the classic guessed-PID mistake, e.g. `wdt:P2046 ?length` when P2046 is *area*."""
    if not PROPERTIES.load():
        return None
    issues = []
    for pid, var in re.findall(r"\b(?:wdt|ps|pq|p|psn|psv):(P\d+)\s+\?(\w+)", query):
        if len(var) < 4 or var.lower().endswith("label"):
            continue
        named = PROPERTIES.exact(var)
        if named and pid not in named:
            issues.append(f"?{var} is bound to {pid} ({PROPERTIES.label(pid)}), but '{var}' is "
                          f"{named[0]} ({PROPERTIES.label(named[0])})")
    return ("Check your properties: " + "; ".join(issues) + ". Fix and rerun if this was a mistake.") if issues else None


async def _legend(query: str) -> str:
    """'P2043=length, Q4022=river, …' for every ID in the query (properties from the local index)."""
    pids = list(dict.fromkeys(re.findall(r"\b(P\d+)\b", query)))[:12]
    qids = list(dict.fromkeys(re.findall(r"\bwd:(Q\d+)\b", query)))[:10]
    names = {p: PROPERTIES.label(p) for p in pids} if PROPERTIES.load() else {}
    try:
        missing = set(qids) | {p for p in pids if not names.get(p)}
        if missing:
            names.update(await labels(missing, "en"))
    except (ToolError, httpx.HTTPError):
        pass
    return ", ".join(f"{i}={names.get(i) or '?'}" for i in pids + qids)


async def run_sparql(query: str) -> dict:
    if (not re.search(r"\blimit\s+\d+", query, re.I) and not re.search(r"\b(count|sum|avg|min|max)\s*\(", query, re.I)
            and not re.match(r"\s*(prefix\s+\S+\s+<[^>]*>\s*)*ask\b", query, re.I)):
        query += f"\nLIMIT {MAX_ROWS}"
    data, _ = await engine.execute(query)
    if "boolean" in data:
        return {"boolean": data["boolean"]}
    cols = data["head"]["vars"]
    bindings = data["results"]["bindings"]
    out = {}
    if warning := _misbound(query):
        out["warning"] = warning
    if re.search(r"[PQ]\d+", query):
        out["ids_in_query"] = await _legend(query)
    out["columns"] = cols[:MAX_COLS]
    if len(cols) > MAX_COLS:
        out["dropped_columns"] = cols[MAX_COLS:]
    out["rows"] = [[engine.cell(row[c])[:MAX_CELL] if c in row else None for c in out["columns"]]
                   for row in bindings[:MAX_ROWS]]
    # Label bare Q-IDs ("Q186541" -> "Q186541 (Kasai River)") so the model never has to guess what they are
    labelled = {c[:-5] for c in out["columns"] if c.endswith("Label")}
    bare = {v for row in out["rows"] for c, v in zip(out["columns"], row)
            if c not in labelled and isinstance(v, str) and re.fullmatch(r"Q\d+", v)}
    if bare:
        try:
            names = await labels(set(list(bare)[:100]), "en")
            out["rows"] = [[f"{v} ({names[v]})" if c not in labelled and v in names and names[v] != v else v
                            for c, v in zip(out["columns"], row)] for row in out["rows"]]
        except (ToolError, httpx.HTTPError):
            pass
    out["total_rows"] = len(bindings)
    if len(bindings) > MAX_ROWS:
        out["note"] = f"showing first {MAX_ROWS} rows; aggregate or narrow the query for the rest"
    elif len(bindings) < 5 and not re.search(r"\b(count|sum|avg|min|max)\s*\(|VALUES|wd:Q\d+\s+(wdt|p):", query, re.I):
        out["hint"] = ("Few rows: Wikidata may lack this property on most such items. Reach it through a related item "
                       "(e.g. wdt:P17/wdt:P30 for continent via country), or read the Wikipedia article or list instead.")
    elif re.search(r"order\s+by\s+desc", query, re.I) and re.search(r"\blimit\s+([1-9]|1\d|2\d)\b", query, re.I):
        out["hint"] = ("Ranking from Wikidata: it often misses items and mixes in parts (tributaries, districts). "
                       "Before answering, check once with wikipedia(title='List of …', find='<these names>, <any "
                       "well-known ones missing>') and use the corrected list.")
    return out


# ---------------------------------------------------------------- Wikipedia

class _Text(HTMLParser):
    """HTML to plain text. Tables become `| a | b |` rows, since list articles keep their data in tables."""
    SKIP = {"style", "script", "sup", "figure", "noscript"}
    SKIP_CLASS = ("mw-editsection", "reference", "navbox", "hatnote", "mw-empty-elt", "reflist", "sidebar",
                  "metadata", "thumb", "shortdescription", "mw-references-wrap", "sortkey", "noprint")
    BLOCK = {"p", "div", "li", "h2", "h3", "h4", "h5", "h6", "dd", "dt", "blockquote", "caption"}
    VOID = {"br", "img", "hr", "wbr", "col", "meta", "link", "input", "source"}

    def __init__(self):
        super().__init__()
        self.out, self.depth, self.stack, self.cells, self.in_row = [], 0, [], 0, False
        self.row_start, self.data_cells = 0, 0

    def handle_starttag(self, tag, attrs):
        if tag in self.VOID:
            if tag == "br" and not self.depth:
                self.out.append(" " if self.cells else "\n")
            return
        a = dict(attrs)
        cls, style = a.get("class") or "", (a.get("style") or "").replace(" ", "")
        skip = self.depth > 0 or tag in self.SKIP or any(c in cls for c in self.SKIP_CLASS) or "display:none" in style
        self.stack.append(skip)
        self.depth += skip
        if skip:
            return
        if tag == "tr":
            self.out.append("\n|")
            self.row_start, self.cells, self.data_cells, self.in_row = len(self.out) - 1, 0, 0, True
        elif tag in ("td", "th"):
            self.cells += 1
            self.data_cells += tag == "td"
            self.out.append(" ")
        elif tag in self.BLOCK and not self.cells:
            self.out.append("\n")
        if tag in ("h2", "h3", "h4"):
            self.out.append("#" * int(tag[1]) + " ")
        if tag == "li" and not self.cells:
            self.out.append("- ")

    def handle_endtag(self, tag):
        if tag in self.VOID or not self.stack:
            return
        self.depth -= self.stack.pop()
        if self.depth:
            return
        if tag in ("td", "th"):
            self.out.append(" |")
        elif tag == "tr":
            if self.cells and not self.data_cells:        # header row: mark it so `find` can keep it
                self.out[self.row_start] = "\n|\x00"
            self.cells, self.in_row = 0, False
        elif tag == "table":
            self.out.append("\n\n")
        elif tag in self.BLOCK and not self.cells:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.depth:
            self.out.append(data.replace("\n", " ") if self.in_row else data)


def html_text(html: str, keep_marks: bool = False) -> str:
    p = _Text()
    p.feed(html)
    text = re.sub(r"[ \t\xa0]+", " ", "".join(p.out))
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    text = re.sub(r"\n(\|\x00?[ |]*)(?=\n)", "", text).strip()     # drop empty table rows
    return text if keep_marks else text.replace("\x00", "")


def wiki_api(lang: str) -> str:
    if not re.fullmatch(r"[a-z\-]{2,12}", lang):
        raise ToolError("Bad language code")
    return f"https://{lang}.wikipedia.org/w/api.php"


async def search_wikipedia(query: str, lang: str = "en", limit: int = 5) -> list:
    data = await get(wiki_api(lang), {"action": "query", "list": "search", "srsearch": query,
                                      "srlimit": min(limit, 10), "srprop": "snippet"})
    return [{"title": r["title"], "snippet": html_text(r["snippet"])}
            for r in data["query"]["search"]]


def _grep(text: str, words: list[str]) -> str:
    """Lines that mention any of the words, plus each table's header row and section headings."""
    words = [w.strip().lower() for w in words if w.strip()]
    out, prev_row = [], False
    for line in text.splitlines():
        if not line.strip():
            continue
        row = line.startswith("|")
        if line.startswith(("#", "|\x00")) or (row and not prev_row) or any(w in line.lower() for w in words):
            out.append(line)
        prev_row = row
    # drop headings and headers that have no matches under them
    keep = []
    for i, line in enumerate(out):
        nxt = out[i + 1] if i + 1 < len(out) else ""
        if (line.startswith("#") and (not nxt or nxt.startswith("#"))):
            continue
        keep.append(line)
    return "\n".join(keep).replace("\x00", "")


async def wikipedia(title: str, section: str | None = None, lang: str = "en", find: str | None = None) -> dict:
    """Open an article by exact or approximate title (or a search phrase) and return its text.
    `find` (comma-separated words) searches the whole article and keeps only matching rows and paragraphs."""
    api = wiki_api(lang)
    others = None
    try:
        meta = await get(api, {"action": "parse", "page": title, "prop": "sections", "redirects": 1})
    except ToolError:          # no exact title: open the best full-text match, list the runners-up
        hits = await search_wikipedia(title, lang, 5)
        if not hits:
            raise ToolError(f"No Wikipedia article matches '{title}'")
        others = [h["title"] for h in hits[1:]]
        meta = await get(api, {"action": "parse", "page": hits[0]["title"], "prop": "sections", "redirects": 1})
    meta = meta["parse"]
    sections = [{"index": s["index"], "title": html_text(s["line"]), "level": int(s["level"])}
                for s in meta["sections"] if s["index"].isdigit()]
    index = "0"
    if section not in (None, "", "0", "intro", "lead"):
        match = next((s for s in sections if s["index"] == str(section)), None) or next(
            (s for s in sections if s["title"].lower() == str(section).lower()), None) or next(
            (s for s in sections if str(section).lower() in s["title"].lower()), None)
        if not match:
            raise ToolError(f"No section '{section}'. Sections: " + "; ".join(
                f"{s['index']}: {s['title']}" for s in sections))
        index = match["index"]
    whole = bool(find) and index == "0"
    page = await get(api, {"action": "parse", "page": meta["title"], "prop": "text", "disabletoc": 1,
                           "disableeditsection": 1, **({} if whole else {"section": index})})
    text = html_text(page["parse"]["text"], keep_marks=bool(find))
    if find:
        text = _grep(text, find.split(",")) or f"(no lines mention {find})"
    out = {
        "title": meta["title"],
        "url": f"https://{lang}.wikipedia.org/wiki/{meta['title'].replace(' ', '_')}",
        "section": ("Whole article" if whole else "Lead") if index == "0"
                   else next(s["title"] for s in sections if s["index"] == index),
        "text": text[:MAX_TEXT] + (" …[truncated]" if len(text) > MAX_TEXT else ""),
    }
    if others:
        out["other_matches"] = others
    if find:
        out["find"] = find
    if index == "0" and not whole:
        out["sections"] = [f"{s['index']}: {'  ' * (s['level'] - 2)}{s['title']}" for s in sections
                           if s["level"] <= 3][:40]
    elif index != "0":
        out["url"] += "#" + out["section"].replace(" ", "_")
    return out


# ---------------------------------------------------------------- Commons
# Filter vocabulary and paging follow CirrusSearch on Commons:
# https://www.mediawiki.org/wiki/Help:CirrusSearch and Structured Data on Commons.

MEDIA = {"image": "filetype:bitmap", "vector": "filetype:drawing", "audio": "filetype:audio",
         "video": "filetype:video", "document": "filetype:office", "3d": "filetype:3D", "any": ""}
LICENSES = {"cc0": "haswbstatement:P275=Q6938433", "public-domain": "haswbstatement:P6216=Q88088423",
            "cc-by-4.0": "haswbstatement:P275=Q20007257", "cc-by-sa-4.0": "haswbstatement:P275=Q18199165",
            "cc-by-3.0": "haswbstatement:P275=Q14947546", "cc-by-sa-3.0": "haswbstatement:P275=Q14946043"}
QUALITY = {"quality": 'hastemplate:"Quality image"', "valued": 'hastemplate:"Valued image"',
           "featured": 'incategory:"Featured pictures on Wikimedia Commons"'}
SORTS = {"newest": "create_timestamp_desc", "oldest": "create_timestamp_asc",
         "recently-edited": "last_edit_desc"}
EXTMETA = ("ImageDescription|ObjectName|Artist|Credit|LicenseShortName|LicenseUrl|AttributionRequired|"
           "UsageTerms|DateTimeOriginal|Categories|Assessments|GPSLatitude|GPSLongitude")
QID = re.compile(r"^[QP]\d+$")


def _quote(value: str) -> str:
    value = value.strip().replace('"', "")
    return f'"{value}"' if " " in value else value


def compile_commons_query(a: dict) -> str:
    """Typed filters -> one CirrusSearch string. Clauses are ANDed; we never emit
    a bare OR next to other clauses, since Cirrus binds OR to the adjacent term only."""
    parts = []
    text = (a.get("query") or "").strip()
    lang = (a.get("caption_lang") or "").strip().lower()
    if text and lang:
        if text.startswith('"') and text.endswith('"') and len(text) > 2:   # exact phrase
            parts.append(f'incaption:"{text[1:-1]}@{lang}"')
        else:                                                                # each word, ANDed
            parts += [f"incaption:{w.strip(chr(34))}@{lang}" for w in text.split()]
    elif text:
        parts.append(text)
    elif lang:
        parts.append(f"hascaption:{lang}")
    parts.append(MEDIA.get(a.get("media") or "image", "filetype:bitmap"))
    for q in a.get("depicts") or []:
        if QID.match(q.strip().upper()):
            parts.append(f"haswbstatement:P180={q.strip().upper()}")
    for s in a.get("statements") or []:
        s = s.replace(" ", "").upper()
        if re.fullmatch(r"-?P\d+(=Q\d+)?", s):
            parts.append(f"-haswbstatement:{s[1:]}" if s.startswith("-") else f"haswbstatement:{s}")
    for c in a.get("categories") or []:
        c = re.sub(r"^Category:", "", c.strip(), flags=re.I)
        if c:
            parts.append(f'{"deepcat" if a.get("deep_category") else "incategory"}:"{c}"')
    if a.get("license") in LICENSES:
        parts.append(LICENSES[a["license"]])
    if a.get("quality") in QUALITY:
        parts.append(QUALITY[a["quality"]])
    for key, kw in (("min_width", "filew:>"), ("min_height", "fileh:>")):
        if isinstance(a.get(key), int) and a[key] > 0:
            parts.append(f"{kw}{a[key]}")
    radius = f"{max(float(a.get('radius_km') or 2), 0.01):g}km"
    if a.get("near_coord"):
        lat, lon = [x.strip() for x in str(a["near_coord"]).split(",")[:2]]
        parts.append(f"nearcoord:{radius},{float(lat)},{float(lon)}")
    elif a.get("near_title"):
        parts.append(f'neartitle:"{radius},{a["near_title"].strip()}"')
    if a.get("uploaded_after"):
        parts.append(f"creationdate:>={a['uploaded_after']}")
    if a.get("uploaded_before"):
        parts.append(f"creationdate:<{a['uploaded_before']}")
    for t in a.get("exclude") or []:
        parts.append("-" + _quote(t))
    if a.get("similar_to"):
        parts.append("morelike:File:" + re.sub(r"^(File|Image):", "", a["similar_to"].strip(), flags=re.I))
    if a.get("raw"):
        parts.append(a["raw"].strip())
    return " ".join(p for p in parts if p) or "prefix:file:"


def media_kind(mime: str) -> str:
    if mime in ("application/pdf", "image/vnd.djvu"):
        return "document"
    if mime.startswith("image/"):
        return "vector" if "svg" in mime else "image"
    if mime.startswith("video/") or mime.endswith("webm"):
        return "video"
    if mime.startswith("audio/") or mime in ("application/ogg", "audio/midi"):
        return "audio"
    return "other"


async def _imageinfo_pages(params: dict) -> tuple[list[dict], dict]:
    """One logical page: imageinfo may arrive split over several `iicontinue`
    responses when thumbnails are scaled, so merge those before paging on."""
    merged: dict[int, dict] = {}
    first, cont = None, {}
    for _ in range(6):
        data = await get(COMMONS, {**params, **cont})
        first = first or data
        for p in data.get("query", {}).get("pages", []):
            old = merged.setdefault(p.get("pageid", id(p)), {})
            info = old.get("imageinfo") or p.get("imageinfo")
            old.update(p)
            if info:
                old["imageinfo"] = info
        cont = data.get("continue") or {}
        if "iicontinue" not in cont:
            break
    pages = sorted(merged.values(), key=lambda p: p.get("index", 0))
    return pages, {"continue": cont, "searchinfo": (first or {}).get("query", {}).get("searchinfo", {})}


async def _structured_data(pageids: list[int], lang: str) -> dict[int, dict]:
    """Structured Data on Commons: captions and depicts (P180) from MediaInfo entities M<pageid>."""
    if not pageids:
        return {}
    try:
        data = await get(COMMONS, {"action": "wbgetentities", "ids": "|".join(f"M{i}" for i in pageids[:50]),
                                   "props": "labels|claims", "languages": f"{lang}|en"})
    except ToolError:
        return {}
    out, qids = {}, set()
    for mid, e in data.get("entities", {}).items():
        if "missing" in e:
            continue
        depicts = [s["mainsnak"]["datavalue"]["value"]["id"]
                   for s in (e.get("statements") or e.get("claims") or {}).get("P180", [])
                   if s.get("mainsnak", {}).get("snaktype") == "value"]
        qids.update(depicts)
        labs = e.get("labels") or {}
        out[int(mid[1:])] = {"caption": (labs.get(lang) or labs.get("en") or {}).get("value"),
                             "depicts": depicts[:8]}
    names = await labels(qids, lang) if qids else {}
    for sd in out.values():
        sd["depicts"] = [f"{names.get(q, q)} ({q})" for q in sd["depicts"]]
    return out


async def search_commons(query: str | None = None, files: list[str] | None = None, limit: int = 8,
                         offset: int = 0, sort: str | None = None, lang: str = "en",
                         subjects: list[str] | None = None, from_set: str | None = None, sets: dict | None = None,
                         **filters) -> dict:
    if from_set:
        return await _set_images(from_set, sets or {}, lang)
    many = [q for q in filters.get("depicts") or [] if QID.match(str(q).strip().upper())]
    if len(many) > 1 and not subjects and not files:
        # several QIDs almost always mean "each of these", not "one image showing all of them"
        names = await labels({q.strip().upper() for q in many}, lang)
        rest = {k: v for k, v in filters.items() if k != "depicts"}
        runs = []
        for q in many[:8]:
            q = q.strip().upper()
            runs.append((names.get(q, q), await search_commons(query, limit=max(2, int(limit or 8) // len(many)),
                                                                sort=sort, lang=lang, depicts=[q], **rest)))
        out, seen = {"results": [], "per_subject": {}}, set()
        for name, r in runs:
            fresh = [{**i, "subject": name} for i in r.get("results", []) if i["file"] not in seen]
            seen.update(i["file"] for i in fresh)
            out["results"] += fresh
            out["per_subject"][name] = (f"{len(fresh)}" + (f" ({r['note']})" if r.get("note") else "")
                                        if "results" in r else f"error: {r.get('error')}")
        return out
    if subjects:
        # "images of all of them": one call, a few files per subject (text search, plus any shared filters)
        subjects = list(dict.fromkeys(x.strip() for x in subjects if x and x.strip()))[:8]
        per = max(2, min(4, int(limit or 8) // len(subjects) or 2))
        shared = {k: v for k, v in filters.items() if k != "depicts"}
        runs = await asyncio.gather(*(search_commons(f"{x} {query or ''}".strip(), limit=per, sort=sort, lang=lang,
                                                     **shared) for x in subjects), return_exceptions=True)
        out, seen = {"results": [], "per_subject": {}}, set()
        for x, r in zip(subjects, runs):
            if isinstance(r, Exception) or "results" not in r:
                out["per_subject"][x] = f"error: {r if isinstance(r, Exception) else r.get('error')}"
                continue
            fresh = [{**i, "subject": x} for i in r["results"] if i["file"] not in seen]
            seen.update(i["file"] for i in fresh)
            out["results"] += fresh
            out["per_subject"][x] = len(fresh)
        return out
    unknown = {k: filters.pop(k) for k, table in (("license", LICENSES), ("quality", QUALITY), ("media", MEDIA),
                                                  ("sort", SORTS)) if k in filters and filters[k] not in table}
    if sort not in SORTS:
        unknown["sort"], sort = sort, None
    unknown = {k: v for k, v in unknown.items() if v}
    try:
        out = await _search_commons(query, files, limit, offset, sort, lang, **filters)
        narrowing = {k: filters[k] for k in ("license", "quality", "min_width", "statements", "categories",
                                             "uploaded_after", "uploaded_before", "caption_lang") if filters.get(k)}
        if not out["results"] and narrowing and not files:
            out = await _search_commons(query, None, limit, offset, sort, lang,
                                        **{k: v for k, v in filters.items() if k not in narrowing})
            out["note"] = f"No results with {narrowing}, so these are without those filters."
        if unknown:
            out["ignored"] = f"Unknown values ignored: {unknown}. License: {list(LICENSES)}; quality: {list(QUALITY)}."
        return out
    except ToolError as e:
        # Structured-data clauses are the expensive ones Commons sheds first when busy:
        # retry once as a plain text search for the same subject.
        depicts = [q.strip().upper() for q in filters.get("depicts") or [] if QID.match(q.strip().upper())]
        if not depicts or files or "busy" not in str(e).lower():
            raise
        names = await labels(set(depicts), lang)
        text = " ".join([*(f'"{names.get(q, q)}"' for q in depicts), query or ""]).strip()
        out = await _search_commons(text, None, limit, offset, sort, lang,
                                    **{k: v for k, v in filters.items() if k != "depicts"})
        out["note"] = "Structured-data search was busy, so these are text matches."
        return out


async def _set_images(ref: str, sets: dict, lang: str) -> dict:
    """One image per item of a saved set, from each item's own image on Wikidata (P18)."""
    name, _, col = ref.strip().lstrip("@").partition(".")
    saved = sets.get(name)
    ids = saved and saved["columns"].get(col or saved["key"])
    if not ids:
        have = [f"@{n}.{c}" for n, s in sets.items() for c in s["columns"]]
        raise ToolError(f"No saved set {ref}. Saved: {', '.join(have) or 'none'}")
    ids = ids[:60]
    names, (data, _) = await asyncio.gather(labels(set(ids), lang), engine.execute(
        f"SELECT ?x ?f WHERE {{ VALUES ?x {{ {' '.join('wd:' + i for i in ids)} }} ?x wdt:P18 ?f }}"))

    def title(f):
        f = re.sub(r"^(File|Image):", "", f).replace("_", " ").strip()
        return f[:1].upper() + f[1:]
    first: dict[str, str] = {}
    for b in data["results"]["bindings"]:
        first.setdefault(engine.cell(b["x"]), title(unquote(b["f"]["value"].rsplit("/", 1)[1])))
    files = list(dict.fromkeys(first.values()))
    runs = [await _search_commons(None, files[i:i + 20], 20, 0, None, lang) for i in range(0, len(files), 20)]
    found = {title(r["file"]): r for run in runs for r in run["results"]}
    return {"from_set": len(ids), "results": [{**found[first[i]], "subject": names.get(i, i)} for i in ids
                                              if first.get(i) in found],
            "no_image": [names.get(i, i) for i in ids if first.get(i) not in found]}


async def _search_commons(query, files, limit, offset, sort, lang, **filters) -> dict:
    limit = max(1, min(int(limit or 8), 20))
    params = {"action": "query", "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata",
              "iiurlwidth": 640, "iiextmetadatafilter": EXTMETA, "iiextmetadatalanguage": lang}
    srsearch = None
    if files:
        params["titles"] = "|".join("File:" + re.sub(r"^(File|Image):", "", f.strip(), flags=re.I)
                                    for f in files[:20])
    else:
        if filters.get("near_title") and not filters.get("near_coord"):
            # Cirrus' neartitle reads coordinates from the *Commons* page of that name,
            # which usually has none; resolve them from Wikipedia instead.
            data = await get(wiki_api(lang), {"action": "query", "prop": "coordinates",
                                              "titles": filters.pop("near_title"), "redirects": 1})
            coords = (data["query"]["pages"][0].get("coordinates") or [None])[0]
            if not coords:
                raise ToolError("That page has no coordinates; pass near_coord instead.")
            filters["near_coord"] = f"{coords['lat']},{coords['lon']}"
        srsearch = compile_commons_query({"query": query, **filters})
        params.update(generator="search", gsrsearch=srsearch, gsrnamespace=6, gsrlimit=limit,
                      gsrinfo="totalhits|suggestion")
        if offset:
            params["gsroffset"] = int(offset)
        if sort in SORTS:
            params["gsrsort"] = SORTS[sort]
    pages, meta = await _imageinfo_pages(params)
    sdc = await _structured_data([p["pageid"] for p in pages if p.get("pageid")], lang)
    results = []
    for p in pages:
        info = (p.get("imageinfo") or [None])[0]
        if not info:
            continue
        m = {k: html_text(str(v.get("value", ""))) for k, v in (info.get("extmetadata") or {}).items()}
        sd = sdc.get(p.get("pageid"), {})
        item = {
            "file": p["title"], "page": info.get("descriptionurl"), "thumb": info.get("thumburl") or info["url"],
            "kind": media_kind(info.get("mime", "")), "width": info.get("width"), "height": info.get("height"),
            "caption": sd.get("caption"), "depicts": sd.get("depicts") or None,
            "title": m.get("ObjectName") or None, "description": m.get("ImageDescription", "")[:300] or None,
            "author": m.get("Artist", "")[:150] or None, "credit": m.get("Credit", "")[:150] or None,
            "license": m.get("LicenseShortName") or None, "license_url": m.get("LicenseUrl") or None,
            "attribution_required": m.get("AttributionRequired") == "true",
            "date_taken": m.get("DateTimeOriginal", "")[:40] or None,
            "categories": m.get("Categories", "").split("|")[:6] if m.get("Categories") else None,
            "assessments": m.get("Assessments") or None,
            "coords": f"{m['GPSLatitude']}, {m['GPSLongitude']}" if m.get("GPSLatitude") else None,
        }
        results.append({k: v for k, v in item.items() if v not in (None, "", [])})
    out = {"results": results}
    if srsearch is not None:
        info = meta["searchinfo"]
        out = {"search": srsearch, "total_hits": info.get("totalhits"), **out}
        if info.get("suggestion"):
            out["did_you_mean"] = info["suggestion"]
        if "gsroffset" in meta["continue"]:
            out["next_offset"] = meta["continue"]["gsroffset"]
    # Many files carry no structured data, so `depicts` alone misses them. Top up a short first page
    # with a plain text search for the subject's name (plus the keywords).
    depicts = [q.strip().upper() for q in filters.get("depicts") or [] if QID.match(q.strip().upper())]
    if depicts and not files and not offset and len(results) < limit:
        names = await labels(set(depicts), lang)
        text = " ".join([*(f'"{names.get(q, q)}"' for q in depicts), query or ""]).strip()
        try:
            extra = await _search_commons(text, None, limit, 0, sort, lang,
                                          **{k: v for k, v in filters.items() if k != "depicts"})
        except ToolError:
            extra = {"results": [], "search": text}
        have = {r["file"] for r in results}
        added = [r for r in extra["results"] if r["file"] not in have][: limit - len(results)]
        out["results"] = results + added
        if added:
            out["text_matches_added"] = f"{len(added)} more found by text search: {extra['search']}"
    return out


async def commons_file_details(file: str, lang: str = "en") -> dict:
    """Full record for one file, including every SDC statement and where it is used."""
    title = "File:" + re.sub(r"^(File|Image):", "", file.strip(), flags=re.I)
    base = await search_commons(files=[title], lang=lang)
    if not base["results"]:
        raise ToolError(f"No such file {title}")
    data = await get(COMMONS, {"action": "query", "titles": title, "prop": "globalusage|info",
                               "guprop": "url", "gulimit": 20})
    page = data["query"]["pages"][0]
    record = base["results"][0]
    record["used_on"] = [u["url"] for u in page.get("globalusage", [])][:20]
    if page.get("pageid"):
        e = (await get(COMMONS, {"action": "wbgetentities", "ids": f"M{page['pageid']}", "props": "claims"}))
        claims = e.get("entities", {}).get(f"M{page['pageid']}", {})
        claims = claims.get("statements") or claims.get("claims") or {}
        ids = set()
        for pid, sts in claims.items():
            for s in sts:
                _refs(s["mainsnak"], ids)
        names = await labels(ids, lang) if ids else {}
        record["structured_data"] = {f"{names.get(pid, pid)} ({pid})": [_fmt(s["mainsnak"], names) for s in sts][:10]
                                     for pid, sts in claims.items()}
    return record


# ---------------------------------------------------------------- schema

def fn(name, description, props, required):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": props, "required": required}}}


PLAN_HELP = """Multi-hop Wikidata query from plain names; IDs are resolved for you. Each step is an object:
where: patterns "subject | property | object[ | qualifiers]". ?vars join patterns. Names, Q/P-IDs, years and "text" are constants.
  Property: a name, "a / b" chain, "^a" reverse, "a+" repeated. Specials: "sitelinks" = fame, "in" = member of a saved set or of "A; B; C".
  Qualifiers: "start time=?s; end time=none".
optional, not: patterns like where. any: [[patterns], [patterns]] = OR.
filter: "?date >= 1990", "?c != France", "?a < ?b". compute: {"age": "?died - ?born"}.
group_by + aggregate: {"n": "count ?x"} (count sum avg min max list). sort: "-?pop" = descending. limit.
per: "?country", keep: 1 = best rows per group (needs sort). select: columns. save: "top" lets later steps use "?x | in | @top"; steps that continue from an earlier ?var are joined.
Class, occupation and place names include subclasses and sub-areas; a P-ID matches exactly. Numbers are in SI units (metres, m², seconds)."""
LANG = {"type": "string", "description": "wiki language, default en"}
S, I, ARR = {"type": "string"}, {"type": "integer"}, {"type": "array", "items": {"type": "string"}}
FROM_SET = {"type": "string", "description": "a saved set such as @prev.city: one image of every item in it"}
SCHEMAS = [
    fn("query_wikidata", PLAN_HELP, {"steps": {"type": "array", "items": {"type": "object"}}}, ["steps"]),
    fn("explore_wikidata", "With `to`: how two items are connected (paths up to 3 hops). Without: which properties "
       "items of a class have and how often, to choose patterns for an unfamiliar topic.", {"item": S, "to": S}, ["item"]),
    fn("find_property", "Wikidata property IDs by name. Local and free.", {"query": S}, ["query"]),
    fn("search_wikidata", "Find Wikidata item IDs (Q…) by name or by description (semantic search, e.g. "
       "'iron lattice tower in Paris'). Never guess Q-IDs. For several things, pass them all in `queries` "
       "in ONE call (top 3 each).", {"query": S, "queries": ARR, "lang": LANG}, []),
    fn("get_wikidata_entity", "An item's label, description, Wikipedia link and statements. "
       "Pass `properties` (PIDs) to fetch only those, including external IDs.",
       {"id": S, "properties": ARR, "lang": LANG}, ["id"]),
    fn("sparql_examples", "Tested raw SPARQL patterns for a task (local, free).",
       {"task": S}, ["task"]),
    fn("run_sparql", "Run raw SPARQL on Wikidata, for what query_wikidata cannot express "
       "(geo radius, text search, unusual paths).", {"query": S}, ["query"]),
    fn("wikipedia", "Open a Wikipedia article by title, approximate title or search phrase. No section: lead text "
       "plus numbered section list. With section (number or title): that section's text. Tables come as | rows. "
       "`find` (comma-separated words) searches the whole article and returns only matching rows and paragraphs: "
       "the cheapest way to pull facts from long articles and lists.",
       {"title": S, "section": S, "find": S, "lang": LANG}, ["title"]),
    fn("search_commons", "Find media on Wikimedia Commons (shown to the user as a credited gallery). A text `query` "
       "alone works, since many files have no structured data. Adding depicts=[QID] makes results precise; short "
       "pages are topped up by text automatically. files=[names] looks up exact files such as Wikidata P18 values.",
       {"query": S, "from_set": FROM_SET, "subjects": {**ARR, "description": "several subjects at once, e.g. names from a list: "
                                                         "a few files each, in one call"},
        "files": ARR, "depicts": ARR,
        "media": {"type": "string", "description": "|".join(MEDIA) + " (default image)"},
        "statements": {**ARR, "description": "SDC filters like P170=Q5582; prefix - to exclude"},
        "categories": ARR, "deep_category": {"type": "boolean"},
        "license": {"type": "string", "description": "only if asked: " + "|".join(LICENSES)},
        "quality": {"type": "string", "description": "only if asked: " + "|".join(QUALITY)},
        "min_width": I, "near_coord": {"type": "string", "description": "lat,lon"},
        "near_title": {"type": "string", "description": "article with coordinates"}, "radius_km": {"type": "number"},
        "uploaded_after": S, "uploaded_before": S, "caption_lang": S, "similar_to": {"type": "string", "description": "file name"},
        "exclude": ARR, "raw": {"type": "string", "description": "extra CirrusSearch clauses"},
        "sort": {"type": "string", "description": "|".join(SORTS)}, "limit": I, "offset": {"type": "integer", "description": "use next_offset"}},
       []),
    fn("commons_file_details", "One Commons file in full: metadata, structured data, pages using it.", {"file": S}, ["file"]),
]
SLIM_COMMONS = fn("search_commons", "Find media on Wikimedia Commons and show it to the user as a credited gallery.",
                  {"query": S, "from_set": FROM_SET, "subjects": {**ARR, "description": "several subjects at once"}, "files": ARR,
                   "depicts": {**ARR, "description": "QIDs"}, "limit": I}, [])
FUNCTIONS = {f.__name__: f for f in (find_property, search_wikidata, get_wikidata_entity, sparql_examples,
                                     run_sparql, wikipedia, search_commons, commons_file_details,
                                     query_wikidata, explore_wikidata)}


def schemas(media: bool) -> list[dict]:
    """Tool definitions for one question. Commons' many filters cost ~450 tokens, so they are sent only
    when the question is about media."""
    return [SLIM_COMMONS if f["function"]["name"] == "search_commons" and not media else f for f in SCHEMAS
            if media or f["function"]["name"] != "commons_file_details"]


async def call(name: str, args: dict, sets: dict | None = None):
    f = FUNCTIONS.get(name)
    if not f:
        return {"error": f"Unknown tool {name}"}
    accepted = inspect.signature(f).parameters
    if not any(p.kind is p.VAR_KEYWORD for p in accepted.values()):
        args = {k: v for k, v in args.items() if k in accepted}
    if "sets" in accepted:                  # results saved earlier in this turn, never the model's to pass
        args["sets"] = {} if sets is None else sets
    try:
        return await f(**args)
    except TypeError as e:
        return {"error": f"Bad arguments: {e}"}
    except (ToolError, httpx.HTTPError, KeyError, ValueError) as e:
        return {"error": str(e) or type(e).__name__}
