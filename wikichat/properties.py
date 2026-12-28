"""Local index of every Wikidata property (~14k), so the model can look up PIDs
as often as it likes without network calls.

Rebuild:  python -m wikichat.properties
"""
import json
from pathlib import Path
import re
import sys
import unicodedata

FILE = Path(__file__).parent / "data" / "properties.json"
QUERY = """SELECT ?p ?label ?desc ?type (GROUP_CONCAT(DISTINCT ?alias; separator="|") AS ?aliases) WHERE {
  ?p a wikibase:Property; wikibase:propertyType ?type. FILTER(?type %s wikibase:ExternalId)
  OPTIONAL { ?p rdfs:label ?label FILTER(LANG(?label) = "en") }
  OPTIONAL { ?p schema:description ?desc FILTER(LANG(?desc) = "en") }
  OPTIONAL { ?p skos:altLabel ?alias FILTER(LANG(?alias) = "en") }
} GROUP BY ?p ?label ?desc ?type"""
ID_WORDS = {"id", "identifier", "code", "number", "isbn", "issn", "doi", "url"}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if not unicodedata.combining(c))


STOP = {"of", "the", "a", "an", "in", "for", "to", "by", "on", "and", "or", "is", "at", "with", "from", "this", "that"}


def tokens(s: str) -> set[str]:
    # crude stemming: a 6-char prefix makes "inhabitants" ~ "inhabiting", "located" ~ "location"
    return {w[:6] for w in re.findall(r"\w+", norm(s)) if w not in STOP}


def rows_to_records(rows: list[dict]) -> list[list]:
    out = []
    for r in rows:
        pid = r["p"]["value"].rsplit("/", 1)[1]
        out.append([pid, r.get("label", {}).get("value", pid), r.get("desc", {}).get("value", ""),
                    r["type"]["value"].rsplit("#", 1)[1],
                    [a for a in r.get("aliases", {}).get("value", "").split("|") if a]])
    return sorted(out, key=lambda x: int(x[0][1:]))


def build() -> int:
    import httpx
    from . import tools          # same User-Agent and contact settings
    rows = []
    for op in ("=", "!="):       # split in two: one query for all ~14k properties is close to the 60 s limit
        r = httpx.get(tools.SPARQL, params={"query": QUERY % op}, timeout=90,
                      headers={**tools.HTTP.headers, "Accept": "application/sparql-results+json"})
        r.raise_for_status()
        rows += r.json()["results"]["bindings"]
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_text(json.dumps(rows_to_records(rows), ensure_ascii=False, separators=(",", ":")))
    return len(rows)


class Index:
    def __init__(self):
        self.records: list[list] = []
        self.by_id: dict[str, list] = {}

    def load(self) -> bool:
        if not self.records and FILE.exists():
            self.records = json.loads(FILE.read_text())
            self.by_id = {r[0]: r for r in self.records}
            # precomputed match keys: normalized label, aliases, and token sets
            self.keys = [(norm(r[1]), [norm(a) for a in r[4]], tokens(r[1]),
                          tokens(" ".join(r[4])), tokens(r[2])) for r in self.records]
        return bool(self.records)

    def exact(self, name: str) -> list[str]:
        """PIDs whose label or alias is exactly `name` (normalized; camelCase and _ split)."""
        q = norm(re.sub(r"(?<=[a-z])(?=[A-Z])|_", " ", name)).strip()
        return [r[0] for r, (lab, aliases, *_) in zip(self.records, self.keys) if q == lab or q in aliases]

    def label(self, pid: str) -> str | None:
        r = self.by_id.get(pid)
        return r[1] if r else None

    def search(self, query: str, limit: int = 8, datatype: str | None = None) -> list[dict]:
        q = norm(query.strip())
        if re.fullmatch(r"p\d+", q):
            hits = [self.by_id[q.upper()]] if q.upper() in self.by_id else []
        else:
            qt = tokens(q)
            wants_id = bool(qt & ID_WORDS)
            scored = []
            for r, (lab, aliases, lt, at, dt) in zip(self.records, self.keys):
                if datatype and r[3].lower() != datatype.lower():
                    continue
                s = 0.0
                if lab == q:
                    s = 100
                elif q in aliases:
                    s = 90
                elif lab.startswith(q):
                    s = 60
                elif any(a.startswith(q) for a in aliases):
                    s = 50
                elif qt and qt <= lt:
                    s = 40
                elif qt and qt <= lt | at:
                    s = 30
                if qt:
                    s += 15 * len(qt & (lt | at)) / len(qt) + 6 * len(qt & dt) / len(qt)
                if s < 8:
                    continue
                if r[3] == "ExternalId" and not wants_id:
                    s -= 25
                s -= len(lab) / 40          # prefer short, general labels on ties
                scored.append((s, r))
            hits = [r for _, r in sorted(scored, key=lambda x: -x[0])[:limit]]
        return [{"id": r[0], "label": r[1], "datatype": r[3], "description": r[2][:160],
                 **({"aliases": r[4][:5]} if r[4] else {})} for r in hits]


INDEX = Index()

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    print(f"Indexed {build()} properties into {FILE}")
