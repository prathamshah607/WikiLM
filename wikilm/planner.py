"""Multi-hop queries from small declarative plans.

The model writes patterns in plain words ("?film | director | ?d"). This module links the names to
Wikidata IDs (checking candidates against the graph, not just the text match), compiles SPARQL, runs it,
and when nothing comes back tries the runner-up IDs, then says which pattern emptied the result.
Results are saved as sets ("@top") that later steps can join on without passing through the model.
"""
import asyncio
from dataclasses import dataclass, field
from datetime import date
import itertools
import math
import re

import httpx

from . import engine
from .properties import INDEX as PROPERTIES, norm
from .web import ToolError

FETCH = 5000            # rows fetched, and so the most a saved set can hold
GROUP_FETCH = 50000     # rows fetched for top-per-group, which is picked here
SHOWN = 25              # rows the model sees
TABLE = 200             # rows the chat page shows
MAX_STEPS = 6

TREE = "wdt:P31/wdt:P279*"
PLACE = "(wdt:P17|wdt:P131*)"
LOCATED = "(wdt:P131+|wdt:P17|wdt:P30|wdt:P17/wdt:P30|wdt:P276/wdt:P131*)"
COUNTRY = re.compile(r", [^,]*\b(country|sovereign state|island nation)\b", re.I)
CONTINENTS = {"Q15", "Q48", "Q46", "Q49", "Q18", "Q55643", "Q51"}
# Posts that change hands: ended terms are dropped and the start date is shown, since Wikidata can lag
OFFICES = {"P6", "P35", "P169", "P488", "P286", "P1037"}
TERMS = {"P39", "P54", "P108", "P26", "P69", "P463", "P102"}        # other statements that carry start and end dates
# Citizens are split between a country and the kingdom that contains it
TWINS = {"Q55": "Q29999", "Q29999": "Q55", "Q35": "Q756617", "Q756617": "Q35"}
# name -> (property, path used when the object is a fixed item, path for ranking candidate objects)
WORDS = {
    "P31": ("instance of|is a|is an|type|kind|class", TREE, "wdt:P31"),
    "P279": ("subclass of|subtype of|kind of", "wdt:P279+", "wdt:P279"),
    "P106": ("occupation|profession|job|works as", "wdt:P106/wdt:P279*", "wdt:P106"),
    "P136": ("genre", "wdt:P136/wdt:P279*", "wdt:P136"),
    "P19": ("born in|place of birth|birthplace|birth place", f"wdt:P19/{PLACE}", "(wdt:P17|wdt:P131)"),
    "P20": ("died in|place of death|death place", f"wdt:P20/{PLACE}", "(wdt:P17|wdt:P131)"),
    "P131": ("located in|in|is in|location|situated in", LOCATED, "(wdt:P17|wdt:P131|wdt:P30)"),
    "P27": ("nationality|citizenship|citizen of|country of citizenship|from country", None, None),
    "P166": ("won|award|awards|award won|received award|won award|prize|award received", None, None),
    "P57": ("directed by|director|film director", None, None),
    "P50": ("written by|author|writer|by author", None, None),
    "P58": ("screenwriter|screenplay by", None, None),
    "P161": ("cast|starring|actor|actors|stars|cast member|features actor", None, None),
    "P86": ("composer|music by|composed by", None, None),
    "P175": ("performer|performed by|singer|sung by|recorded by", None, None),
    "P170": ("creator|painter|painted by|artist|created by|sculptor", None, None),
    "P112": ("founded by|founder|founders", None, None),
    "P571": ("founded|date founded|founding date|inception|established|created on", None, None),
    "P577": ("publication date|release date|released|published|release year", None, None),
    "P569": ("born|birth date|date of birth|birthday|born on", None, None),
    "P570": ("died|death date|date of death|died on", None, None),
    "P26": ("spouse|married to|wife|husband", None, None),
    "P40": ("child|children|son|daughter", None, None),
    "P69": ("educated at|studied at|alma mater|university attended|attended", None, None),
    "P108": ("employer|works at|worked at|works for|employed by", None, None),
    "P39": ("position held|position|office held|held office", None, None),
    "P35": ("head of state", None, None),
    "P6": ("head of government|mayor|prime minister", None, None),
    "P36": ("capital|capital city", None, None),
    "P17": ("country", None, None),
    "P30": ("continent|on continent", None, None),
    "P37": ("official language", None, None),
    "P1412": ("languages spoken|speaks|speaks language", None, None),
    "P407": ("language|language of work", None, None),
    "P364": ("original language", None, None),
    "P495": ("country of origin|origin country|made in", None, None),
    "P47": ("borders|shares border with|neighbours|neighbors|bordering", None, None),
    "P403": ("flows into|mouth|mouth of river", None, None),
    "P2044": ("elevation|altitude|elevation above sea level", None, None),
    "P2048": ("height|tall", None, None),
    "P2043": ("length|long", None, None),
    "P2046": ("area|surface area|size", None, None),
    "P1082": ("population|inhabitants|number of inhabitants", None, None),
    "P2131": ("gdp|nominal gdp", None, None),
    "P2132": ("gdp per capita", None, None),
    "P2142": ("box office|gross|revenue of film", None, None),
    "P2130": ("cost|budget", None, None),
    "P1066": ("student of|teacher", None, None),
    "P184": ("doctoral advisor|phd advisor|advisor", None, None),
    "P737": ("influenced by", None, None),
    "P361": ("part of", "wdt:P361+", "wdt:P361"),
    "P171": ("parent taxon|taxon", "wdt:P171+", "wdt:P171"),
    "P625": ("coordinates|coordinate location|coords", None, None),
    "P276": ("venue|held at|takes place at", None, None),
    "P138": ("named after", None, None),
    "P463": ("member of", None, None),
    "P54": ("plays for|member of sports team|team", None, None),
    "P118": ("league", None, None),
    "P641": ("sport", None, None),
    "P159": ("headquarters|headquartered in|headquarters location", None, None),
    "P169": ("ceo|chief executive officer", None, None),
    "P585": ("date|point in time|when|year", None, None),
    "P580": ("start time|start|since|from", None, None),
    "P582": ("end time|end|until|to", None, None),
    "P400": ("platform", None, None),
    "P178": ("developer|developed by", None, None),
}
WORD_PID = {w: pid for pid, (words, *_) in WORDS.items() for w in words.split("|")}
# Everyday classes and values, linked without a lookup
ITEMS = {
    "Q5": "human|person|people", "Q11424": "film|movie", "Q5398426": "television series|tv series|tv show",
    "Q571": "book", "Q7725634": "literary work|novel", "Q482994": "album", "Q7366": "song", "Q7889": "video game",
    "Q3305213": "painting", "Q515": "city", "Q5119": "capital city", "Q3624078": "sovereign state|country",
    "Q6256": "nation", "Q35657": "U.S. state|us state", "Q4022": "river", "Q23397": "lake", "Q8502": "mountain",
    "Q8072": "volcano", "Q23442": "island", "Q33506": "museum", "Q3918": "university", "Q11303": "skyscraper",
    "Q12280": "bridge", "Q4830453": "business|company", "Q891723": "public company", "Q7278": "political party",
    "Q476028": "football club", "Q11344": "chemical element", "Q16521": "taxon", "Q40218": "spacecraft",
    "Q26529": "space probe", "Q9143": "programming language", "Q34770": "language", "Q198": "war", "Q178561": "battle",
    "Q169470": "physicist", "Q593644": "chemist", "Q170790": "mathematician", "Q36180": "writer", "Q49757": "poet",
    "Q1028181": "painter", "Q36834": "composer", "Q33999": "actor", "Q2526255": "film director",
    "Q82594": "computer scientist", "Q901": "scientist", "Q82955": "politician", "Q4964182": "philosopher",
    "Q6581072": "female|woman|women", "Q6581097": "male|man|men",
    "Q15": "Africa", "Q48": "Asia", "Q46": "Europe", "Q49": "North America", "Q18": "South America", "Q55643": "Oceania",
}
WORD_ITEM = {norm(w): (q, words.split("|")[0]) for q, words in ITEMS.items() for w in words.split("|")}
# Everyday relations that are really two hops
CHAINS = {"country of birth": "P19 / P17", "birth country": "P19 / P17", "born in country": "P19 / P17",
          "country of death": "P20 / P17", "grandchild": "child / child", "grandchildren": "child / child",
          "capital population": "P36 / P1082"}
VAR = r"\?[A-Za-z_]\w*"


@dataclass
class Linked:
    """One name in the plan and the IDs it could mean, best first."""
    text: str
    ids: list[str]
    names: dict[str, str] = field(default_factory=dict)
    sure: bool = True

    def note(self) -> str:
        i = self.ids[0]
        name = self.names.get(i, "")
        if norm(name).startswith(norm(self.text)):
            name = name[len(self.text):].lstrip(", ")
        return f"{self.text} = {i}" + (f" ({name})" if name else "")


@dataclass
class Pattern:
    """One 's | p | o | qualifiers' line."""
    raw: str
    s: str
    path: list          # [(Linked or keyword, inverse?, suffix)]
    o: str
    quals: list[tuple]
    optional: bool = False


# ------------------------------------------------------------------ names -> IDs

def link_property(text: str) -> Linked:
    t = text.strip()
    bare = re.sub(r"^(wdt|p|ps|pq):", "", t)
    if re.fullmatch(r"[Pp]\d+", bare):
        pid = bare.upper()
        return Linked(t, [pid], {pid: PROPERTIES.label(pid) or "?"})
    key = norm(t).replace("_", " ").strip()
    first = WORD_PID.get(key)
    exact = [p for p in PROPERTIES.exact(t) if PROPERTIES.by_id[p][3] != "ExternalId"]
    found = [h["id"] for h in PROPERTIES.search(key, 4)]
    label_match = [p for p in exact if norm(PROPERTIES.label(p) or "") == key]
    # loose matches are alternatives only when nothing matched exactly
    ids = list(dict.fromkeys([*([first] if first else []), *label_match, *exact] or found))[:4]
    if not ids:
        ids = list(dict.fromkeys(PROPERTIES.exact(t)))[:3]
    if not ids:
        raise ToolError(f"No property matches '{t}'. Try find_property with other words.")
    return Linked(t, ids, {i: PROPERTIES.label(i) or i for i in ids}, sure=bool(first or exact))


def _singular(name: str) -> str | None:
    if re.search(r"(ss|us|is)$", name) or not name.endswith("s") or " of " in name:
        return None
    return name[:-3] + "y" if name.endswith("ies") else name[:-1]


async def _candidates(text: str) -> dict[str, dict]:
    """Keyword and semantic search merged: id -> {label, description, rank, exact}."""
    from .tools import _hybrid_search, WIKIDATA
    from .web import get

    async def keyword(q):
        try:
            data = await get(WIKIDATA, {"action": "wbsearchentities", "search": q, "type": "item",
                                        "language": "en", "uselang": "en", "limit": 7})
        except (ToolError, httpx.HTTPError):
            return []
        return [{"id": e["id"], "label": e.get("label"), "description": e.get("description"),
                 "alias": (e.get("match") or {}).get("text")} for e in data.get("search", [])]

    one = _singular(text)
    runs = await asyncio.gather(keyword(text), *([keyword(one)] if one else []), _hybrid_search(text, "en"))
    forms = {norm(x) for x in (text, one) if x}
    cands: dict[str, dict] = {}
    for hits in runs:
        for rank, h in enumerate((hits or [])[:7]):
            c = cands.setdefault(h["id"], {**h, "rank": rank, "exact": 0})
            c["rank"] = min(c["rank"], rank)
            for name, value in ((h.get("label"), 2), (h.get("alias"), 1.5)):
                if name and norm(name) in forms:       # "NASA" is not the plant genus "Nasa"
                    c["exact"] = max(c["exact"], value - (0.7 if text.isupper() and not name.isupper() else 0))
    if not cands:
        raise ToolError(f"No Wikidata item matches '{text}'. Check the spelling or use search_wikidata.")
    return cands


async def link_items(slots: dict[str, tuple[tuple[str, ...], bool]]) -> dict[str, Linked]:
    """Names -> items. `slots` maps each name to (property paths it is used with, is it the subject?).
    Ambiguous names are settled by how often each candidate fills that slot in the graph, in one query."""
    out, pending = {}, []
    for text in slots:
        q = re.fullmatch(r"(?:wd:)?([Qq]\d+)", text)
        known = WORD_ITEM.get(norm(text)) or WORD_ITEM.get(norm(_singular(text) or ""))
        if q:
            out[text] = Linked(text, [q[1].upper()])
        elif known:
            out[text] = Linked(text, [known[0]], {known[0]: known[1]})
        else:
            pending.append(text)
    cands = dict(zip(pending, await asyncio.gather(*(_candidates(t) for t in pending))))
    branches, index = [], []
    for t in pending:
        paths, subject = slots[t]
        clear = [i for i, c in cands[t].items() if c["exact"]]
        if len(cands[t]) < 2 or len(clear) == 1 and cands[t][clear[0]]["rank"] == 0:
            continue                                  # nothing to settle
        values = " ".join(f"wd:{i}" for i in cands[t])
        for p in paths:
            branches.append(f"{{ SELECT ?c (COUNT(*) AS ?n) ({len(index)} AS ?slot) WHERE {{ VALUES ?c {{ {values} }} "
                            + (f"?c {p} ?o" if subject else f"?x {p} ?c") + " } GROUP BY ?c }")
        branches.append(f"{{ SELECT ?c (?k AS ?n) ({len(index) + 1000} AS ?slot) WHERE {{ VALUES ?c {{ {values} }} "
                        "?c wikibase:sitelinks ?k } }")
        index.append(t)
    uses: dict[tuple, int] = {}         # how often a candidate fills the slot
    fame: dict[tuple, int] = {}         # its number of Wikipedia articles
    if branches:
        try:
            data, _ = await engine.execute(f"SELECT ?slot ?c ?n WHERE {{ {' UNION '.join(branches)} }}", ttl=86400,
                                           timeout=8, probe=True)
            for b in data["results"]["bindings"]:
                if "c" in b:
                    slot = int(float(b["slot"]["value"]))
                    into = fame if slot >= 1000 else uses
                    k = (index[slot % 1000], engine.cell(b["c"]))
                    into[k] = into.get(k, 0) + int(float(b["n"]["value"]))
        except (ToolError, httpx.HTTPError):
            pass                                      # text ranking still stands
    for t in pending:
        def score(i, t=t):
            n = math.log10(1 + uses.get((t, i), 0))
            known = 0.6 * math.log10(1 + fame.get((t, i), 0))
            if not n and not slots[t][1] and any((t, j) in uses for j in cands[t]):
                n = -2                          # others fill this slot, this one never does
            return (min(n, 1) if slots[t][1] else 0.7 * n) + known + cands[t][i]["exact"] - 0.5 * cands[t][i]["rank"]
        order = sorted(cands[t], key=score, reverse=True)
        names = {i: (cands[t][i]["label"] or i) + (f", {cands[t][i]['description'][:60]}"
                                                   if cands[t][i].get("description") else "") for i in order}
        if cands[t][order[0]]["exact"]:         # likewise, don't offer loose matches next to an exact one
            order = [i for i in order if cands[t][i]["exact"]]
        out[t] = Linked(t, order[:3], names, sure=bool(cands[t][order[0]]["exact"]))
    return out


# ------------------------------------------------------------------ parsing

def _split_path(text: str) -> list[str]:
    """'place of birth / country' is a chain, but some property labels contain a slash themselves."""
    return [text] if "/" not in text or PROPERTIES.exact(text) else [t.strip() for t in text.split("/") if t.strip()]


def parse_pattern(raw, optional: bool = False) -> Pattern:
    parts = [str(x).strip() for x in (raw if isinstance(raw, list) else str(raw).split("|"))]
    if len(parts) < 3 or not all(parts[:3]):
        raise ToolError(f"Pattern '{raw}' must be 'subject | property | object', e.g. '?film | director | ?d'")
    s, p, o = parts[:3]
    p = CHAINS.get(p.lower(), p)
    special = {"in": "in", "sitelinks": "sitelinks", "popularity": "sitelinks", "fame": "sitelinks", "name": "name",
               "label": "name"}.get(p.lower())
    if special == "in" and not (o.startswith("@") or ";" in o):
        special = None                          # '?x | in | Paris' means located in
    path: list = []
    if special:
        path = [special]
    else:
        for step in _split_path(p):
            inverse = step.startswith("^")
            step = step.lstrip("^").strip()
            suffix = step[-1] if step[-1] in "+*" else ""
            path.append((link_property(step.rstrip("+*")), inverse, suffix))
    quals = []
    for q in re.split(r"[;,]\s*(?=[^;,=]+=)", parts[3]) if len(parts) > 3 and parts[3] else []:
        if "=" not in q:
            raise ToolError(f"Qualifier '{q}' must look like 'start time=?start' or 'end time=none'")
        name, value = (x.strip() for x in q.split("=", 1))
        quals.append((link_property(name), value))
    if quals and (special or len(path) != 1 or path[0][1] or path[0][2]):
        raise ToolError(f"Qualifiers need one plain property: '{raw}'")
    return Pattern(" | ".join(parts), s, path, o, quals, optional)


def _is_var(t: str) -> bool:
    return bool(re.fullmatch(VAR, t))


def _literal(t: str) -> str | None:
    if re.fullmatch(r'"[^"]*"', t) or re.fullmatch(r"-?\d+(\.\d+)?", t):
        return t
    return f'"{t}T00:00:00Z"^^xsd:dateTime' if re.fullmatch(r"\d{4}-\d\d-\d\d", t) else None


def _datatype(pid: str) -> str:
    rec = PROPERTIES.by_id.get(pid)
    return rec[3] if rec else ""


def _lines(value, nested: bool = False) -> list:
    """A field as a list, whether the model sent one string, a list, or a list of lists."""
    value = [value] if isinstance(value, str) else list(value or [])
    return value if nested else [x for v in value for x in (
        v if isinstance(v, list) and any("|" in str(i) for i in v) else [v])]


def _fusible(a: dict, b: dict) -> bool:
    """Is step `b` the next hop of step `a`, rather than a separate question? Then they are one join."""
    if any(a.get(k) for k in ("limit", "aggregate", "per", "group_by")) or not (a.get("where") or a.get("any")):
        return False
    lines = [str(x) for x in _lines(b.get("where")) + _lines(b.get("optional"))]
    if any("@" in x for x in lines):
        return False
    if not lines:
        return True
    first = re.findall(VAR, " ".join(map(str, _lines(a.get("where")) + [a.get("any") or ""])))
    later = re.findall(VAR, " ".join(lines))
    shared = [v for v in later if v in first]
    if not shared:
        return False
    fixed = any(not _is_var(t.strip()) for x in lines for t in (x.split("|") + ["?", "?"])[0:3:2])
    # "?f directed by Nolan" then "?f directed by Spielberg" are two questions; going on from ?f's ?actor is one
    return not fixed or later[0] in first and later[0] != first[0]


def _fuse(a: dict, b: dict) -> dict:
    out = {**a, **{k: v for k, v in b.items() if v}}
    for k in ("where", "optional", "not", "filter"):
        out[k] = list(dict.fromkeys(map(str, _lines(a.get(k)) + _lines(b.get(k)))))
    out["any"] = _lines(a.get("any"), True) + _lines(b.get("any"), True)
    out["compute"] = {**(a.get("compute") or {}), **(b.get("compute") or {})}
    if not b.get("select"):
        out.pop("select", None)
    return out


class Plan:
    """A parsed step: links its names, then compiles to SPARQL."""

    def __init__(self, spec: dict, sets: dict, earlier: dict | None = None):
        self.spec, self.sets = spec, sets
        self.carry = ""                         # VALUES clause with variables from the step before

        def lines(key):
            return _lines(spec.get(key), nested=key == "any")
        self.where = [parse_pattern(r) for r in lines("where")] + [parse_pattern(r, True) for r in lines("optional")]
        self.without = [parse_pattern(r) for r in lines("not")]
        self.any = [[parse_pattern(r) for r in ([g] if isinstance(g, str) else g)] for g in lines("any")]
        self._normalize()
        if not self.where and not self.any:
            raise ToolError("A step needs at least one 'where' pattern")
        self.filters = [str(f) for f in lines("filter")]
        self.compute = spec.get("compute") or {}
        self.aggregate = spec.get("aggregate") or {}
        self.group = [self._v(v) for v in lines("group_by")]
        self.items: dict[str, Linked] = {}
        self.types: dict[str, str] = {}         # variable -> datatype
        self.owner: dict[str, str] = {}         # quantity variable -> variable it describes
        self.units: list[str] = []
        self.narrow = False                     # direct classes only, for when the full query times out
        self.anchored = bool(self.any)          # does the join start from something selective?
        self.order: list[str] = []              # variables by first appearance
        for p in self.patterns():
            last = p.path[-1]
            for t in (p.s, p.o, *(v for _, v in p.quals)):
                if _is_var(t) and t not in self.order and p not in self.without:
                    self.order.append(t)
            if last == "sitelinks" and _is_var(p.o):
                self.types[p.o] = "Count"
            elif last == "name":
                self.types[p.o] = "String"
            elif last == "in" or not _is_var(p.o) and not last[1]:
                pass
            elif isinstance(last, tuple) and not last[1] and _is_var(p.o):
                self.types.setdefault(p.o, _datatype(last[0].ids[0]))
                self.owner.setdefault(p.o, p.s)
                if last[0].ids[0] in OFFICES and len(p.path) == 1 and not p.quals and p not in self.without:
                    self.order.append(f"{p.o}_since")
                    self.types[f"{p.o}_since"] = "Time"
            given = {q.ids[0] for q, _ in p.quals}
            if "P580" in given and "P582" not in given and p.path[0][0].ids[0] in OFFICES and _is_var(p.o):
                p.quals.append((link_property("end time"), f"{p.o}_until"))     # so ended terms are visible
                self.order.append(f"{p.o}_until")
            for q, v in p.quals:
                if _is_var(v):
                    self.types.setdefault(v, _datatype(q.ids[0]))
        for name in self.compute:
            self.types[self._v(name)] = "Number"
        if earlier:
            self._carry_over(earlier)

    def _normalize(self) -> None:
        """Accept two common slips: 'x | property | none' for a missing value, and the dates of a post or
        membership written as facts about the person ('?who | start time | ?s')."""
        kept = []
        for p in self.where:
            step = p.path[0]
            pid = step[0].ids[0] if isinstance(step, tuple) and len(p.path) == 1 and not step[1] else ""
            if pid in ("P580", "P582") and not p.quals:
                host = next((q for q in self.where if q is not p and isinstance(q.path[0], tuple) and len(q.path) == 1
                             and not q.path[0][1] and (q.o == p.s and q.path[0][0].ids[0] in TERMS | OFFICES
                                                       or q.s == p.s and q.path[0][0].ids[0] in TERMS)), None)
                if host:
                    host.quals.append((step[0], p.o))
                    continue
            if p.o.lower() == "none" and not p.quals:
                self.without.append(Pattern(p.raw, p.s, p.path, f"?none{len(self.without)}", []))
                continue
            kept.append(p)
        self.where = kept

    def _carry_over(self, earlier: dict) -> None:
        """Bind variables left open here to the previous step's rows, as the plan's author would expect:
        those no pattern binds, or every shared one when the step names nothing fixed itself."""
        mine = self.patterns()
        text = " ".join([*self.filters, *map(str, self.compute.values()), *map(str, self.aggregate.values()),
                         str(self.spec.get("select") or ""), " ".join(self.group)])
        fixed = any(not _is_var(t) for p in mine for t in (p.s, p.o)) or any(p.path[0] == "in" for p in mine)
        used = set(self.order) | set(re.findall(VAR, text)) | {self._v(a) for a in re.findall(
            r"[A-Za-z_]\w*", str(self.spec.get("select") or ""))}
        made = {self._v(n) for n in [*self.compute, *self.aggregate]}
        names = [v for v in earlier["cols"] if v in used - made and (not fixed or v not in self.order)]
        if not names:
            return
        idx = [earlier["cols"].index(v) for v in names]
        rows = []
        for r in earlier["rows"][:3000]:
            # a merged cell ("a; b") stands for several rows
            for combo in itertools.islice(itertools.product(*((r[i] or "").split("; ") for i in idx)), 50):
                terms = [f"wd:{v}" if re.fullmatch(r"Q\d+", v) else _literal(v) or "UNDEF" for v in combo]
                if any(t != "UNDEF" for t in terms):
                    rows.append(f"({' '.join(terms)})")
        if not rows:
            return
        self.carry = f"VALUES ({' '.join(names)}) {{ {' '.join(dict.fromkeys(rows))} }}"
        self.anchored = True
        for v in names:
            self.types.setdefault(v, earlier["types"].get(v))
        self.order = [*(v for v in names if v not in self.order), *self.order]

    @staticmethod
    def _v(name: str) -> str:
        name = (re.match(r"\?\w+", str(name).strip()) or [str(name).strip()])[0]
        if not _is_var("?" + name.lstrip("?")):
            raise ToolError(f"'{name}' is not a variable name")
        return "?" + name.lstrip("?")

    def patterns(self) -> list[Pattern]:
        return [*self.where, *(p for g in self.any for p in g), *self.without]

    # ---- linking

    async def link(self) -> None:
        slots: dict[str, tuple[set, bool]] = {}

        def want(text, path, subject):
            if text.lower() == "none" or _is_var(text) or _literal(text) or text.startswith("@"):
                return
            slots.setdefault(text, (set(), subject))[0].update([path] if path else [])
        for p in self.patterns():
            first, last = p.path[0], p.path[-1]
            if last == "in":
                for name in p.o.split(";") if not p.o.startswith("@") else []:
                    if name.strip():
                        want(name.strip(), None, True)
                continue
            if isinstance(first, str):
                want(p.s, None, True)
                continue
            pid, inverse, _ = first
            want(p.s, f"{'^' if inverse else ''}wdt:{pid.ids[0]}", True)
            pid, inverse, _ = last
            anchor = WORDS.get(pid.ids[0], (0, 0, None))[2]
            want(p.o, f"{'^' if inverse else ''}{anchor or 'wdt:' + pid.ids[0]}", False)
            for q, v in p.quals:
                want(v, f"pq:{q.ids[0]}", False)
        for name in self._filter_names():
            want(name, None, True)
        self.items = await link_items({t: (tuple(sorted(paths)), subj) for t, (paths, subj) in slots.items()})

    def _filter_names(self) -> list[str]:
        out = []
        for f in self.filters:
            for m in COMPARE.finditer(f):
                rhs = m[3].strip()
                if self.types.get(m[1], "WikibaseItem") == "WikibaseItem" and m[2] in ("=", "!=") \
                        and not _is_var(rhs) and not _literal(rhs):
                    out.append(rhs)
        return out

    # ---- compiling

    def term(self, t: str) -> str:
        if _is_var(t):
            return t
        return _literal(t) or "wd:" + self.items[t].ids[0]

    def _values(self, var: str, o: str) -> str:
        if o.startswith("@"):
            name, _, col = o[1:].partition(".")
            saved = self.sets.get(name)
            if saved is None:
                raise ToolError(f"No saved set @{name}. Saved: {', '.join('@' + k for k in self.sets) or 'none'}")
            ids = saved["columns"].get(col or saved["key"])
            if ids is None:
                raise ToolError(f"@{name} has no column {col}. Columns: {', '.join(saved['columns'])}")
        else:
            ids = [self.items[n.strip()].ids[0] for n in o.split(";") if n.strip()]
        return f"VALUES {var} {{ {' '.join('wd:' + i for i in ids)} }}"

    def pattern(self, p: Pattern, n: str) -> str:
        """SPARQL for one pattern; `n` keeps helper variables unique."""
        s, kind = self.term(p.s), p.path[0]
        if kind == "in":
            return self._values(s, p.o)
        if kind == "sitelinks":
            return f"{s} wikibase:sitelinks {self.term(p.o)} ."
        if kind == "name":
            a, b = f"?n{n}_a", f"?n{n}_b"
            return (f'OPTIONAL {{ {s} rdfs:label {a} FILTER(LANG({a}) = "en") }} OPTIONAL {{ {s} rdfs:label {b} '
                    f'FILTER(LANG({b}) = "mul") }} BIND(COALESCE({a}, {b}) AS {p.o})')
        # items may be given as @set in the object slot of any property
        if p.o.startswith("@"):
            return self._values(f"?o{n}", p.o) + " " + self.pattern(
                Pattern(p.raw, p.s, p.path, f"?o{n}", p.quals), n + "v")
        pid = p.path[0][0].ids[0]
        target = self.items[p.o].ids[0] if p.o in self.items else None
        if len(p.path) == 1 and not p.quals and not p.path[0][1]:
            if pid == "P31" and target in ("Q3624078", "Q6256") and not re.search(r"P31$", p.path[0][0].text, re.I):
                # today's states: subclasses and dissolved ones would bring in empires and old republics
                return f"{s} wdt:P31 wd:Q3624078 . FILTER NOT EXISTS {{ {s} wdt:P576 [] }}"
            if pid == "P27" and target in TWINS:
                return f"VALUES ?tw{n} {{ wd:{target} wd:{TWINS[target]} }} {s} wdt:P27 ?tw{n} ."
        if pid in OFFICES and len(p.path) == 1 and _is_var(p.o) and not p.quals and not p.path[0][1] and not p.path[0][2]:
            st = f"?st{n}"
            return (f"{s} p:{pid} {st} . {st} a wikibase:BestRank ; ps:{pid} {p.o} . "
                    f"FILTER NOT EXISTS {{ {st} pq:P582 [] }} OPTIONAL {{ {st} pq:P580 {p.o}_since }}")
        if p.quals:
            st = f"?st{n}"
            links = [f"{s} p:{pid} {st} .", f"{st} ps:{pid} {self.term(p.o)} ."]
            if _is_var(p.s) and not _is_var(p.o):
                links.reverse()                       # start from the known end
            out = [" ".join(links) + f" MINUS {{ {st} wikibase:rank wikibase:DeprecatedRank }}"]
            for q, v in p.quals:
                prop = f"{st} pq:{q.ids[0]} "
                if v.lower() == "none":
                    out.append(f"FILTER NOT EXISTS {{ {prop} [] }}")
                elif _is_var(v):
                    out.append(f"OPTIONAL {{ {prop} {v} }}")
                elif re.fullmatch(r"\d{4}", v) and _datatype(q.ids[0]) == "Time":
                    out.append(f"{prop} {st}t{q.ids[0]} . FILTER(YEAR({st}t{q.ids[0]}) = {v})")
                else:
                    out.append(f"{prop} {self.term(v)} .")
            return " ".join(out)
        last, inverse, suffix = p.path[-1]
        if _is_var(p.o) and self.types.get(p.o) == "Quantity" and not inverse and not suffix:
            # best-ranked statement, in SI base units where a conversion exists
            st, head = f"?st{n}", ""
            if len(p.path) > 1:
                head, s = f"{s} {self._path(p.path[:-1], False)} ?h{n} . ", f"?h{n}"
            pid = last.ids[0]
            unit = f"{p.o}__unit"
            if unit not in self.units:
                self.units.append(unit)
            return (f"{head}{s} p:{pid} {st} . {st} a wikibase:BestRank ; psv:{pid} ?r{n} . "
                    f"?r{n} wikibase:quantityAmount ?ra{n} ; wikibase:quantityUnit ?ru{n} . "
                    f"OPTIONAL {{ {st} psn:{pid} ?q{n} . ?q{n} wikibase:quantityAmount ?qa{n} ; "
                    f"wikibase:quantityUnit ?qu{n} }} "
                    f"BIND(COALESCE(?qa{n}, ?ra{n}) AS {p.o}) BIND(COALESCE(?qu{n}, ?ru{n}) AS {unit})")
        fixed = not _is_var(p.o)
        path = self._path(p.path, fixed)
        if self.narrow:
            path = path.replace(TREE, "wdt:P31").replace("wdt:P106/wdt:P279*", "wdt:P106")
        if fixed and p.o in self.items:               # a known kind of place needs only one branch
            q = self.items[p.o].ids[0]
            if q in CONTINENTS:
                path = path.replace(LOCATED, "(wdt:P17/wdt:P30|wdt:P30)").replace(PLACE, "wdt:P17/wdt:P30")
            elif COUNTRY.search(self.items[p.o].names.get(q, "")):
                path = path.replace(LOCATED, "wdt:P17").replace(PLACE, "wdt:P17")
        return f"{s} {path} {self.term(p.o)} ."

    @staticmethod
    def _path(path: list, fixed: bool) -> str:
        out = []
        for i, (prop, inverse, suffix) in enumerate(path):
            pid = prop.ids[0]
            # words widen to subclasses or containing places when the object is fixed; a literal P-ID is exact
            wide = WORDS.get(pid, (0, None, 0))[1] if fixed and i == len(path) - 1 and not suffix and not inverse \
                and not re.search(r"P\d+$", prop.text, re.I) else None
            out.append(("^" if inverse else "") + (wide or f"wdt:{pid}{suffix}"))
        return "/".join(out)

    def expression(self, e: str, arithmetic: bool = False) -> str:
        """'?d > 1990', '?x != Germany', 'year(?a) - year(?b)' -> SPARQL."""
        def compare(m):
            var, op, rhs = m[1], m[2].strip().lower(), m[3].strip()
            kind = self.types.get(var)
            if op in ("contains", "starts with"):
                fn = "CONTAINS" if op == "contains" else "STRSTARTS"
                text = rhs.strip("\"'").lower().replace("\\", "").replace('"', "")
                return f'{fn}(LCASE(STR({var})), "{text}")'
            if kind == "Time" and re.fullmatch(r"-?\d{1,4}", rhs):
                return f"YEAR({var}) {op} {rhs}"
            if rhs in self.items and op in ("=", "!="):
                return f"{var} {op} wd:{self.items[rhs].ids[0]}"
            return f"{var} {op} {_literal(rhs) or rhs}"
        out = e if arithmetic else COMPARE.sub(compare, e)
        if arithmetic and "(" not in e:          # '?died - ?born' means years
            out = re.sub(VAR, lambda m: f"YEAR({m[0]})" if self.types.get(m[0]) == "Time" else m[0], out)
        out = re.sub(r"\bdistance\s*\(", "geof:distance(", out, flags=re.I)
        out = re.sub(r"\b(now|today)\b(\(\))?", "NOW()", out, flags=re.I)
        return re.sub(r"\)\s+and\s+|\s+and\s+(?=[?A-Z(!])", lambda m: (")" if m[0][0] == ")" else "") + " && ",
                      re.sub(r"\s+or\s+(?=[?A-Z(!])", " || ", out, flags=re.I), flags=re.I)

    def _ordered(self, patterns: list[tuple[int, Pattern]]) -> list[tuple[int, Pattern]]:
        """Most selective first, then whatever joins to it, so an engine can run them as written."""
        bound = set(re.findall(VAR, self.carry + " ".join(f"{p.s} {p.o}" for g in self.any for p in g)))
        todo, out = list(patterns), []

        def cost(x):
            p = x[1]
            s_known, o_known = not _is_var(p.s) or p.s in bound, not _is_var(p.o) or p.o in bound
            last = p.path[-1]
            pid = last[0].ids[0] if isinstance(last, tuple) else ""
            states = pid == "P31" and p.o in self.items and self.items[p.o].ids[0] in ("Q3624078", "Q6256")
            broad = pid in BROAD - {"P30"} or pid in ("P31", "P21") and not states
            if p.optional:
                return 100
            if p.path[0] == "in" or not _is_var(p.s) or p.o.startswith("@"):
                return 0
            if s_known and o_known:
                return 3 if broad else 2
            if s_known:
                return 4
            if p.o in bound:                          # backwards through "country" means everything in it
                return 25 if broad else 4
            return (20 if broad else 1) if o_known else 50
        while todo:
            best = min(todo, key=cost)
            self.anchored = self.anchored or cost(best) <= 1
            todo.remove(best)
            out.append(best)
            if not best[1].optional:
                bound |= set(re.findall(VAR, f"{best[1].s} {best[1].o} " + " ".join(v for _, v in best[1].quals)))
        return out

    def body(self, where: list[Pattern] | None = None, rest: bool = True, ignore: str = "") -> str:
        out = []
        listed = self.where if where is None else where
        # sets first, then required patterns, then optional ones
        for i, p in self._ordered(list(enumerate(listed))):
            text = self.pattern(p, str(i))
            out.append(f"OPTIONAL {{ {text} }}" if p.optional else text)
        if rest:
            if self.any:
                out.insert(0, " UNION ".join(
                    "{ " + " ".join(self.pattern(p, f"u{g}_{i}") for i, p in enumerate(group)) + " }"
                    for g, group in enumerate(self.any)))
            for i, p in enumerate(self.without):
                out.append(f"FILTER NOT EXISTS {{ {self.pattern(p, f'x{i}')} }}")
        if self.carry:
            out.insert(0, self.carry)
        late = self._aliases()
        for name, e in self.compute.items() if rest else ():
            if not self._uses(str(e), late):
                out.append(f"BIND({self.expression(str(e), True)} AS {self._v(name)})")
        known = set(re.findall(VAR, " ".join(out)))
        for f in self.filters:
            if not self._uses(f, late) and not self._uses(f, {ignore}) and (rest or set(re.findall(VAR, f)) <= known):
                out.append(f"FILTER({self.expression(f)})")
        return "\n  ".join(out)

    def _aliases(self) -> set[str]:
        names = {self._v(a) for a in self.aggregate}
        for name, e in self.compute.items():             # computed from aggregates: applied outside the grouping
            if self._uses(str(e), names):
                names.add(self._v(name))
        return names

    @staticmethod
    def _uses(e: str, names: set[str]) -> bool:
        return bool(set(re.findall(VAR, e)) & names)

    def sort(self) -> list[tuple[str, bool]]:
        keys = self.spec.get("sort") or []
        out = []
        for k in [keys] if isinstance(keys, str) else keys:
            m = re.search(r"\??([A-Za-z_]\w*)", re.sub(r"\b(desc|asc)(ending)?\b", "", str(k), flags=re.I))
            if m:
                out.append(("?" + m[1], bool(re.search(r"^\s*-|\bdesc", str(k), re.I))))
        return out

    def columns(self) -> list[str]:
        if self.aggregate:
            extra = [self._v(n) for n, e in self.compute.items() if self._uses(str(e), self._aliases())]
            return [*self.group, *(self._v(a) for a in self.aggregate), *extra]
        chosen = self.spec.get("select") or []
        cols = [self._v(c) for c in ([chosen] if isinstance(chosen, str) else chosen)]
        # labels come with the items, so a requested ?xLabel is just ?x
        cols = [c[:-5] if c.endswith("Label") and c not in self.order and c[:-5] in self.order else c for c in cols]
        dated = [v for v in self.order if v.endswith("_since")]
        if len(dated) == 1:                     # the office's start date, under the name people expect
            cols = [dated[0] if c in ("?since", "?start") and c not in self.order else c for c in cols]
        cols += [c + end for c in cols for end in ("_since", "_until") if c + end in self.order and c + end not in cols]
        cols = cols or [*self.order, *(self._v(c) for c in self.compute)][:8]
        for v, _ in self.sort():
            if v not in cols:
                cols.append(v)
        per = self.spec.get("per")
        if per and self._v(per) not in cols:
            cols.append(self._v(per))
        known = {*self.order, *(self._v(c) for c in self.compute)}
        if missing := [c for c in cols if c not in known]:
            raise ToolError(f"{', '.join(missing)} not bound by any pattern. Variables: {', '.join(sorted(known))}")
        return list(dict.fromkeys(cols))

    def limit(self) -> int | None:
        try:
            return max(1, int(self.spec["limit"])) if self.spec.get("limit") else None
        except (TypeError, ValueError):
            return None

    def sparql(self) -> str:
        body, cols, limit = self.body(), self.columns(), self.limit()
        order = " ".join(f"{'DESC' if d else 'ASC'}({v})" for v, d in self.sort())
        tail = f"\nORDER BY {order}" if order else ""
        if self.spec.get("per"):
            return f"SELECT DISTINCT {' '.join(cols + self._shown_units(cols))} WHERE {{\n  {body}\n}}{tail}\nLIMIT {GROUP_FETCH}"
        if not self.aggregate:
            n = min(limit * 4 + 20, FETCH) if limit else FETCH        # room to merge repeated items
            return f"SELECT DISTINCT {' '.join(cols + self._shown_units(cols))} WHERE {{\n  {body}\n}}{tail}\nLIMIT {n}"
        # Aggregates run over distinct (group, item, value) rows, so joins cannot double count.
        outer, inner, keys = [], [], list(self.group)
        for alias, e in self.aggregate.items():
            m = re.fullmatch(rf"\s*(count|sum|avg|average|mean|min|max|list)\s*\(?\s*(?:distinct\s+)?({VAR})\s*\)?\s*",
                             str(e), re.I)
            if not m:
                raise ToolError(f"Aggregate '{e}' must be like 'count ?x', 'avg ?h', 'max ?d' or 'list ?name'")
            fn, var = m[1].lower(), m[2]
            if var not in self.order and var not in {self._v(c) for c in self.compute}:
                raise ToolError(f"{var} in aggregate '{alias}' is not bound by any pattern")
            fn = {"average": "avg", "mean": "avg"}.get(fn, fn)
            if fn in ("sum", "avg") and self.owner.get(var):
                value = f"{var}__v"
                owner = self.owner[var]
                if owner not in keys and owner.startswith("?"):
                    keys.append(owner)
                if f"(MAX({var}) AS {value})" not in inner:
                    inner.append(f"(MAX({var}) AS {value})")       # one value per item
                outer.append(f"({fn.upper()}({value}) AS {self._v(alias)})")
                continue
            if var not in keys:
                keys.append(var)
            outer.append(f"(COUNT(DISTINCT {var}) AS {self._v(alias)})" if fn == "count" else
                         f'(GROUP_CONCAT(DISTINCT REPLACE(STR({var}), "^.*/", ""); separator="; ") AS {self._v(alias)})'
                         if fn == "list" else f"({fn.upper()}({var}) AS {self._v(alias)})")
        distinct = f"SELECT DISTINCT {' '.join(keys)} WHERE {{\n  {body}\n  }}" if not inner else \
            f"SELECT {' '.join(keys + inner)} WHERE {{\n  {body}\n  }}" + (f" GROUP BY {' '.join(keys)}" if keys else "")
        group = f" GROUP BY {' '.join(self.group)}" if self.group else ""
        late = self._aliases()
        post = [f"BIND({self.expression(str(e), True)} AS {self._v(n)})" for n, e in self.compute.items()
                if self._uses(str(e), late)]
        post += [f"FILTER({self.expression(f)})" for f in self.filters if self._uses(f, late)]
        core = f"SELECT {' '.join(self.group + outer)} WHERE {{ {{ {distinct} }} }}{group}"
        if post:
            core = f"SELECT * WHERE {{ {{ {core} }} {' '.join(post)} }}"
        return f"{core}{tail}\nLIMIT {limit or FETCH}"

    def _shown_units(self, cols: list[str]) -> list[str]:
        return [u for u in self.units if u[:-6] in cols]

    def links(self) -> list[Linked]:
        props = [step[0] for p in self.patterns() for step in p.path if isinstance(step, tuple)]
        return [*props, *(q for p in self.patterns() for q, _ in p.quals), *self.items.values()]


COMPARE = re.compile(rf"({VAR})\s*(<=|>=|!=|=|<|>|\bcontains\b|\bstarts with\b)\s*"
                     r"(\"[^\"]*\"|-?\d[\d.\-]*|\?\w+(?:\s*[-+*/]\s*[\w?.]+)*|[A-Z][^&|()<>=]*?(?=\s+(?:and|or)\s+[?(!]|\s*(?:&&|\|\||\)|$))|[^&|()<>=\s]+)",
                     re.I)


# ------------------------------------------------------------------ running

def _rows(data: dict, cols: list[str]) -> tuple[list[list], dict[str, set]]:
    units: dict[str, set] = {}
    rows = []
    for b in data["results"]["bindings"]:
        rows.append([engine.cell(b.get(c[1:])) for c in cols])
        for k, v in b.items():
            if k.endswith("__unit"):
                units.setdefault("?" + k[:-6], set()).add(engine.cell(v))
    return list(map(list, dict.fromkeys(map(tuple, rows)))), units


def _tidy(rows: list[list], cols: list[str], plan: Plan) -> list[list]:
    """One row per item: keep the top value when ranking by a number, else join the one column that varies."""
    if not rows or plan.aggregate or plan.types.get(cols[0]) not in (None, "WikibaseItem"):
        return rows
    groups: dict[str, list[list]] = {}
    for r in rows:
        groups.setdefault(r[0], []).append(r)
    sort = plan.sort()
    ranked = bool(sort) and plan.types.get(sort[0][0]) in ("Quantity", "Number", "Time") \
        and plan.owner.get(sort[0][0], cols[0]) == cols[0]
    out = []
    for g in groups.values():
        varying = [i for i in range(len(cols)) if len({r[i] for r in g}) > 1]
        if ranked and cols.index(sort[0][0]) in varying:
            best = [r for r in g if r[cols.index(sort[0][0])] == g[0][cols.index(sort[0][0])]]
            varying = [i for i in varying if len({r[i] for r in best}) > 1]
            g = best
        if len(varying) == 1:
            i = varying[0]
            values = list(dict.fromkeys(r[i] for r in g if r[i]))
            out.append([*g[0][:i], "; ".join(values[:6]) + (f"; +{len(values) - 6}" if len(values) > 6 else ""),
                        *g[0][i + 1:]])
        else:
            out += g
    return out


def _stale(plan: Plan, cols: list[str], rows: list[list]) -> str | None:
    """Terms that began long ago may simply never have been closed on Wikidata."""
    offices = {p.path[0][0].ids[0] for p in plan.where if isinstance(p.path[0], tuple)} & OFFICES
    named = {v for p in plan.where for q, v in p.quals if q.ids[0] == "P580"}
    starts = [i for i, c in enumerate(cols) if c in named or c.endswith("_since")]
    if not offices or not starts:
        return None
    limit = date.today().year - 5
    if not any(re.match(r"\d{4}", r[i] or "") and int(r[i][:4]) < limit for r in rows for i in starts):
        return None
    where = "wikipedia(title='List of current heads of state and government', find='<the names of the places>')" \
        if offices & {"P6", "P35"} else "wikipedia"
    return ("Some terms began over 5 years ago and Wikidata may have missed a successor. If the question is about "
            f"current holders, confirm with {where} before answering, or say which ones are unconfirmed")


async def _current_leaders(plan: Plan, cols: list[str], table: list[list[str]]) -> dict | None:
    """Wikipedia's rows for the places whose leaders may be out of date on Wikidata."""
    from .tools import wikipedia
    place = next((p.s for p in plan.where if isinstance(p.path[0], tuple) and p.path[0][0].ids[0] in ("P6", "P35")), None)
    if place not in cols or len(table) > SHOWN:
        return None
    names = list(dict.fromkeys(r[cols.index(place)].split(" (Q")[0] for r in table))

    def key(name):               # "Congo, Democratic Republic of the" is "Democratic Republic of the Congo"
        return frozenset(re.findall(r"\w+", norm(name))) - {"the", "of", "and"}
    words = {n: max(key(n) - {"republic", "democratic", "kingdom", "united", "states", "islands"} or key(n), key=len)
             for n in names if key(n)}
    try:
        page = await wikipedia("List of current heads of state and government", find=",".join(words.values()))
    except (ToolError, httpx.HTTPError, KeyError):
        return None
    lines = [line.strip("| ") for line in page["text"].splitlines()]
    found = {n: line[:130] for line in lines for n in names if key(re.sub(r"\[.*?\]", "", line.split("|")[0])) == key(n)}
    if not found:
        return None
    missing = [n for n in names if n not in found]
    return {"note": "Wikipedia's current leaders. Where they differ from the table, Wikidata is out of date: use these "
                    "and say so.", "url": page["url"], "rows": list(found.values()),
            **({"unconfirmed": f"{', '.join(missing)}: not checked, so don't claim Wikipedia confirms them"}
               if missing else {})}


def _top_per(rows: list[list], i: int, keep: int) -> list[list]:
    seen: dict = {}
    out = []
    for r in rows:
        seen[r[i]] = seen.get(r[i], 0) + 1
        if seen[r[i]] <= keep:
            out.append(r)
    return out


async def _counts(bodies: list[str], what: str, timeout: float = 10) -> list[int | None]:
    """Several counts in one query."""
    parts = " UNION ".join(f"{{ SELECT (COUNT({what}) AS ?n) ({i} AS ?i) WHERE {{\n  {b}\n}} }}"
                           for i, b in enumerate(bodies))
    try:
        data, _ = await engine.execute(f"SELECT ?i ?n WHERE {{ {parts} }}", timeout=timeout, probe=True)
        found = {int(float(b["i"]["value"])): int(float(b["n"]["value"])) for b in data["results"]["bindings"]}
    except (ToolError, httpx.HTTPError, KeyError, ValueError):
        found = {}
    return [found.get(i) for i in range(len(bodies))]


async def _coverage(plan: Plan) -> str | None:
    """For a ranking: how many items have the value at all. Silent gaps are Wikidata's main trap."""
    sort = plan.sort()
    if not sort or plan.aggregate or plan.any or plan.types.get(sort[0][0]) not in ("Quantity", "Time"):
        return None
    var, item = sort[0][0], plan.owner.get(sort[0][0])
    base = [p for p in plan.where if p.o != var and not p.optional]
    if not item or not any(p.s == item or p.o == item for p in base) or any(p.s == var for p in base):
        return None
    try:
        total, known = await _counts([plan.body(base, False, var),
                                      plan.body([p for p in plan.where if not p.optional], False, var)], f"DISTINCT {item}")
    except ToolError:
        return None
    if not total or known is None or known >= total:
        return None
    return f"{known:,} of {total:,} matching items have '{var[1:]}' on Wikidata; the rest are missing from this result"


async def _diagnose(plan: Plan) -> dict:
    """Which pattern emptied the result, and what the surviving items do have."""
    required = [p for p in plan.where if not p.optional]
    if not required:
        return {"why_empty": "No branch of 'any' matched."}
    counts = await _counts([plan.body(required[:i + 1], False) for i in range(min(len(required), 8))], "*")
    if all(n is None for n in counts):
        return {"why_empty": "No rows, and the query service was too busy to say which pattern is at fault."}
    for i, n in enumerate(counts):
        if n == 0:
            p = required[i]
            before = f"{counts[i - 1]:,} matches before it" if i and counts[i - 1] else "it has no matches by itself"
            out = {"why_empty": f"Pattern '{p.raw}' (with any filter on its variables) removes everything; {before}."}
            if i and p.s.startswith("?") and any(p.s in (q.s, q.o) for q in required[:i]):
                try:
                    data, _ = await engine.execute(
                        f"SELECT ?p (COUNT(DISTINCT {p.s}) AS ?n) WHERE {{ {{ SELECT DISTINCT {p.s} WHERE {{ "
                        f"{plan.body(required[:i], False)} }} LIMIT 500 }} {p.s} ?w ?any . ?p wikibase:directClaim ?w }} "
                        "GROUP BY ?p ORDER BY DESC(?n) LIMIT 60", timeout=12, probe=True, ordered=True)
                    pids = [engine.cell(b["p"]) for b in data["results"]["bindings"]]
                    out[f"properties_{p.s[1:]}_has"] = ", ".join(
                        f"{PROPERTIES.label(x)} ({x})" for x in pids
                        if PROPERTIES.label(x) and _datatype(x) not in ("ExternalId", "CommonsMedia"))[:700]
                except (ToolError, httpx.HTTPError):
                    pass
            return out
    return {"why_empty": "Every pattern matches, so a filter, 'not' pattern or the overall combination excludes all rows."}


async def _repair(plan: Plan) -> tuple[dict, str, str] | None:
    """Swap in runner-up IDs, one name at a time, least certain names first."""
    swaps = [(link, alt) for link in sorted(plan.links(), key=lambda x: x.sure) for alt in link.ids[1:3]
             if not re.fullmatch(r"[PQ]\d+", link.text)]
    seen, tries = set(), []
    for link, alt in swaps:
        if (link.text, alt) in seen or len(tries) >= 3:
            continue
        seen.add((link.text, alt))
        same = [x for x in plan.links() if x.text == link.text]
        old = [x.ids for x in same]
        for x in same:
            x.ids = [alt]
        try:
            tries.append((link.text, link.names.get(alt, alt), alt, plan.sparql()))
        finally:
            for x, ids in zip(same, old):
                x.ids = ids

    for text, name, alt, query in tries:
        try:
            data, _ = await engine.execute(query, timeout=12, probe=True, ordered=plan.anchored)
        except (ToolError, httpx.HTTPError):
            continue
        if _has_rows(data):
            return data, query, f"No rows with the first reading, so '{text}' was read as {name} ({alt}). Check that fits."
    return None


def _has_rows(data: dict) -> bool:
    """False for no rows, and for a lone aggregate row that only says zero."""
    b = data["results"]["bindings"]
    return bool(b) and not (len(b) == 1 and all(v["value"] in ("0", "0.0", "") for v in b[0].values()))


async def run_step(spec: dict, sets: dict, earlier: dict | None = None) -> dict:
    from .tools import labels
    plan = Plan(spec, sets, earlier)
    await plan.link()
    query, cols = plan.sparql(), plan.columns()

    async def main():
        nonlocal query
        try:
            return *await engine.execute(query, ordered=plan.anchored, patience=35), None
        except ToolError as e:
            plan.narrow = True
            smaller = plan.sparql()
            if "timed out" not in str(e) or smaller == query:
                raise
            query = smaller
            return *await engine.execute(query, ordered=plan.anchored, patience=35), \
                "The full query timed out, so this covers direct instances only, not subclasses; items may be missing"
    (data, ran_on, narrowed), coverage = await asyncio.gather(main(), _coverage(plan))
    out: dict = {"understood": "; ".join(dict.fromkeys(
        x.note() for x in plan.links() if norm(x.text) != norm(x.names.get(x.ids[0], "")) and x.ids[0] not in x.text))}
    if not _has_rows(data):
        fixed = await _repair(plan)
        if fixed:
            data, query, out["repaired"] = fixed
            coverage = None
        else:
            return {**out, "rows": 0, **await _diagnose(plan), "_sparql": query}
    rows, units = _rows(data, cols)
    capped = len(data["results"]["bindings"]) >= (GROUP_FETCH if spec.get("per") else FETCH)
    limit = plan.limit()
    if spec.get("per"):
        try:
            keep = max(1, int(spec.get("keep") or 1))
        except (TypeError, ValueError):
            keep = 1
        rows = _top_per(rows, cols.index(plan._v(spec["per"])), keep)
    else:
        rows = _tidy(rows, cols, plan)
    rows = rows[:limit] if limit else rows

    # save every item column as a set
    saved = {}
    for i, c in enumerate(cols):
        ids = [q for r in rows for q in re.findall(r"\bQ\d+\b", r[i] or "")] \
            if plan.types.get(c) in (None, "WikibaseItem") or re.match(r"Q\d+$", rows[0][i] or "") else []
        if ids:
            saved[c[1:]] = list(dict.fromkeys(ids))
    name = re.sub(r"\W", "", str(spec.get("save") or "")) or str(len(sets) + 1)
    if saved:
        sets[name] = {"key": next(iter(saved)), "columns": saved}

    shown = rows[:TABLE]
    unit_ids = {u for s in units.values() for u in s if u and u != "Q199"}
    ids = {q for r in shown for v in r for q in re.findall(r"\bQ\d+\b", v or "")} | unit_ids
    try:
        names = await labels(ids, "en") if ids else {}
    except (ToolError, httpx.HTTPError):
        names = {}

    def text(v):
        return "" if v is None else re.sub(r"\bQ\d+\b", lambda m: f"{names[m[0]]} ({m[0]})"
                                           if names.get(m[0], m[0]) != m[0] else m[0], v)[:240]
    table = [[text(v) for v in r] for r in shown]
    try:
        skip = min(max(0, int(spec.get("offset") or 0)), max(0, len(table) - 1))
    except (TypeError, ValueError):
        skip = 0
    heads = [c[1:] for c in cols]
    for i, c in enumerate(cols):
        found = [names.get(u, u) for u in units.get(c, ()) if u and u != "Q199"]
        if found:
            heads[i] += f" [{'/'.join(sorted(found)[:3])}]"
            if len(found) > 1:
                out["warning"] = f"{c} mixes units ({', '.join(sorted(found)[:5])}); values are not comparable"
    if narrowed:
        out["warning"] = narrowed
    if capped:
        out["warning"] = "Row cap reached, so this may be incomplete; narrow the query or aggregate"
    if coverage:
        out["coverage"] = coverage
    out["rows"] = len(rows)
    out["table"] = [" | ".join(heads), *(" | ".join(r) for r in table[skip:skip + SHOWN])]
    if stale := _stale(plan, cols, rows):
        out["verify"] = await _current_leaders(plan, cols, table) or stale
    if saved:
        out["saved_as"] = f"@{name}" + (f" (columns {', '.join('@' + name + '.' + c for c in saved)})" if len(saved) > 1 else "")
    out.update(_sparql=query, _table={"columns": heads, "rows": table, "total": len(rows)}, _engine=ran_on,
               _raw={"cols": cols, "rows": rows, "types": plan.types})
    return {k: v for k, v in out.items() if v not in ("", None)}


async def query_wikidata(steps: list | dict, sets: dict | None = None) -> dict:
    """Run plan steps in order; later ones can use earlier results through @names."""
    if not PROPERTIES.load():
        raise ToolError("Property index missing; run: python -m wikilm.properties")
    sets = {} if sets is None else sets
    steps = [steps] if isinstance(steps, dict) else steps
    if not isinstance(steps, list) or not steps or not all(isinstance(s, dict) for s in steps):
        raise ToolError("steps must be a list of plan objects")
    merged: list[dict] = []
    for spec in steps:
        if merged and _fusible(merged[-1], spec) and not any(
                f"@{merged[-1].get('save')}" in str(s) for s in steps if merged[-1].get("save")):
            merged[-1] = _fuse(merged[-1], spec)
        else:
            merged.append(spec)
    steps = merged
    out, earlier = [], None
    for i, spec in enumerate(steps[:MAX_STEPS]):
        try:
            out.append(await run_step(spec, sets, earlier))
            earlier = out[-1].pop("_raw", None) or earlier
        except (ToolError, httpx.HTTPError) as e:
            out.append({"error": str(e) or type(e).__name__})
        if not out[-1].get("rows") and i + 1 < len(steps):
            out.append({"skipped": f"{len(steps) - i - 1} later step(s) not run, because step {i + 1} gave no rows"})
            break
    return {"error": out[0]["error"]} if len(out) == 1 and "error" in out[0] else {"steps": out}


# ------------------------------------------------------------------ exploring

DULL = {"P31", "P21", "P1343", "P5008", "P6104", "P735", "P734", "P1889", "P910", "P1424", "P5125", "P8989", "P2959",
        "P1412", "P103", "P6886", "P7763", "P6216", "P1151", "P1740", "P1792", "P1464", "P1465", "P7867", "P2633",
        "P421", "P530", "P972", "P485", "P3716", "P1830", "P971", "P4224", "P301", "P12596", "P10241"}
BROAD = {"P27", "P17", "P106", "P140", "P172", "P30", "P495", "P407", "P364", "P136", "P101", "P641", "P509", "P1196",
         "P552", "P37", "P38", "P279", "P91", "P1050", "P19", "P20", "P551", "P937", "P131", "P463"}


async def _one(name: str) -> tuple[str, str]:
    link = (await link_items({name: ((), True)}))[name]
    return link.ids[0], link.names.get(link.ids[0], link.ids[0])


async def _neighbours(q: str) -> dict[str, list]:
    """Item -> [(property, direction, sitelinks)] one hop away."""
    data, _ = await engine.execute(
        f"SELECT ?p ?m ?k ?d WHERE {{ {{ wd:{q} ?w ?m BIND(1 AS ?d) }} UNION {{ ?m ?w wd:{q} BIND(0 AS ?d) }} "
        "?p wikibase:directClaim ?w . ?m wikibase:sitelinks ?k } ORDER BY DESC(?k) LIMIT 4000", ttl=3600, timeout=15, ordered=True, patience=30)
    out: dict[str, list] = {}
    for b in data["results"]["bindings"]:
        p, m = engine.cell(b["p"]), engine.cell(b["m"])
        if p not in DULL and re.fullmatch(r"Q\d+", m) and m != q:
            out.setdefault(m, []).append((p, b["d"]["value"] == "1", int(b["k"]["value"])))
    return out


def _arrow(p: str, forward: bool) -> tuple[str, bool]:
    return PROPERTIES.label(p) or p, forward


def _facts(path: list, names: dict[str, str]) -> str:
    """A path as plain statements. Arrows get misread, which turns real links into invented ones."""
    seen, out = set(), []

    def name(q):
        text = names.get(q, q) + ("" if q in seen else f" ({q})")
        seen.add(q)
        return text
    for (a, _), (b, (prop, forward)) in zip(path, path[1:]):
        x, y = name(a), name(b)
        out.append(f"{prop} of {x}: {y}" if forward else f"{prop} of {y}: {x}")
    return "; ".join(out)


async def connect(a: str, b: str) -> dict:
    """Shortest interesting links between two items, up to three hops, in either direction."""
    from .tools import labels
    (qa, na), (qb, nb) = await asyncio.gather(_one(a), _one(b))
    near_a, near_b = await asyncio.gather(_neighbours(qa), _neighbours(qb))

    def cost(*edges):          # family and mentor links beat shared countries; famous midpoints beat obscure ones
        return sum(3 if p in BROAD else 0 for p, _, _ in edges) - min(math.log10(1 + edges[0][2]), 2)
    paths = [(-9, [(qa, None), (qb, _arrow(p, f))]) for p, f, _ in near_a.get(qb, [])]
    for m in near_a.keys() & near_b.keys():
        e1 = min(near_a[m], key=lambda e: e[0] in BROAD)
        e2 = min(near_b[m], key=lambda e: e[0] in BROAD)
        paths.append((cost(e1, e2), [(qa, None), (m, _arrow(e1[0], e1[1])), (qb, _arrow(e2[0], not e2[1]))]))
    if sum(c < 1 for c, _ in paths) < 3:
        def closest(near):
            keep = [m for m in near if any(p not in BROAD for p, _, _ in near[m]) and m not in (qa, qb)]
            return sorted(keep, key=lambda m: -near[m][0][2])[:250]
        left, right = closest(near_a), closest(near_b)
        if left and right:
            try:
                data, _ = await engine.execute(
                    f"SELECT ?m ?p ?n ?d WHERE {{ VALUES ?m {{ {' '.join('wd:' + x for x in left)} }} "
                    f"VALUES ?n {{ {' '.join('wd:' + x for x in right)} }} "
                    "{ ?m ?w ?n BIND(1 AS ?d) } UNION { ?n ?w ?m BIND(0 AS ?d) } ?p wikibase:directClaim ?w } LIMIT 3000",
                    ttl=3600, timeout=20, probe=True, ordered=True)
                for r in data["results"]["bindings"]:
                    m, p, n = (engine.cell(r[k]) for k in ("m", "p", "n"))
                    if p in DULL or m == n:
                        continue
                    e1 = min(near_a[m], key=lambda e: e[0] in BROAD)
                    e2 = min(near_b[n], key=lambda e: e[0] in BROAD)
                    mid = (p, r["d"]["value"] == "1", 0)
                    paths.append((cost(e1, mid, e2) + 2, [(qa, None), (m, _arrow(e1[0], e1[1])), (n, _arrow(*mid[:2])),
                                                          (qb, _arrow(e2[0], not e2[1]))]))
            except (ToolError, httpx.HTTPError):
                pass
    paths.sort(key=lambda x: x[0])
    best = list({str(p): p for _, p in paths}.values())[:10]
    names = await labels({q for p in best for q, _ in p}, "en") if best else {}
    return {"from": f"{na} ({qa})", "to": f"{nb} ({qb})",
            "reading": "Each line is one chain of facts, 'property of A: B'. State only these facts; don't infer others.",
            "paths": [_facts(p, names) for p in best] or "No link within three hops"}


async def explore_wikidata(item: str, to: str | None = None) -> dict:
    """With `to`: how two items connect. Otherwise: which properties items of a class carry, and how often."""
    if not PROPERTIES.load():
        raise ToolError("Property index missing; run: python -m wikilm.properties")
    if to:
        return await connect(item, to)
    link = (await link_items({item: (("wdt:P31",), False)}))[item]
    q = link.ids[0]
    data, _ = await engine.execute(
        f"SELECT ?p (COUNT(DISTINCT ?x) AS ?n) WHERE {{ {{ SELECT ?x WHERE {{ ?x wdt:P31 wd:{q} }} LIMIT 2000 }} "
        "?x ?w ?o . ?p wikibase:directClaim ?w } GROUP BY ?p ORDER BY DESC(?n) LIMIT 150", ttl=86400, timeout=20,
        ordered=True, patience=30)
    rows = [(engine.cell(b["p"]), int(float(b["n"]["value"]))) for b in data["results"]["bindings"]]
    total = max((n for _, n in rows), default=0)
    useful = [(p, n) for p, n in rows if PROPERTIES.label(p) and _datatype(p) not in ("ExternalId", "CommonsMedia")]
    if not total:
        return {"class": f"{link.names.get(q, q)} ({q})", "note": "Nothing is an instance of this; try a class such as 'film'."}
    return {"class": f"{link.names.get(q, q)} ({q})",
            "properties": [f"{PROPERTIES.label(p)} ({p}, {_datatype(p)}): {100 * n // total}%" for p, n in useful[:35]]}
