"""One-shot templates in the plan language of `query_wikidata`, one per kind of question.

The server picks the closest ones for each question and shows them to the model, so it starts from a
working example instead of a blank page. `python -m wikilm.recipes` runs every one of them live.
"""
import asyncio
import json
import math
import re
import sys

from .properties import norm, tokens

# (name, cue regex, example question, steps)
RECIPES = [
    ("find a list", r"\b(list|which|what are|name (all|the|some)|all the|every|show me)\b",
     "Which films did Christopher Nolan direct?",
     [{"where": ["?film | instance of | film", "?film | director | Christopher Nolan"],
       "optional": ["?film | publication date | ?date"], "sort": "?date"}]),
    ("property of a list", r"\b(their|each|of (all|each|those|these|them)|along with|with (the|their|its))\b",
     "List the Nordic Council members with their capitals and populations",
     [{"where": ["?country | member of | Nordic Council"],
       "optional": ["?country | capital | ?capital", "?country | population | ?pop"], "sort": "-?pop"}]),
    ("sort / top N", r"\b(top|largest|biggest|longest|tallest|highest|smallest|most|least|rank|sort|order(ed)? by|\w+est)\b",
     "The 5 highest mountains in Africa",
     [{"where": ["?m | instance of | mountain", "?m | located in | Africa", "?m | elevation | ?height"],
       "sort": "-?height", "limit": 5}]),
    ("top N, then a property of them", r"\b(of the \w* ?\d* ?\w*est|top \d+.*\b(and|their|whose)|capitals? of the)\b",
     "Who leads the governments of the 5 most populous countries in Africa?",
     [{"save": "top", "where": ["?c | instance of | sovereign state", "?c | continent | Africa", "?c | population | ?pop"],
       "sort": "-?pop", "limit": 5},
      {"where": ["?c | in | @top", "?c | head of government | ?leader"], "optional": ["?leader | date of birth | ?born"]}]),
    ("best in each group", r"\b(each|every|per|for all)\b.*\b(\w+est|most|top)\b|\b(\w+est|most)\b.*\b(each|every|per)\b",
     "The most populous city of each Nordic country",
     [{"save": "nordic", "where": ["?country | member of | Nordic Council"]},
      {"where": ["?country | in | @nordic", "?city | instance of | city", "?city | country | ?country",
                 "?city | population | ?pop"],
       "sort": "-?pop", "per": "?country", "keep": 1, "select": ["?country", "?city", "?pop"]}]),
    ("chain of hops", r"\b(whose|who(se)? .* (of|whose)|of the .* of the|'s .*'s|where the|that (was|were|is|are))\b",
     "Which universities did the doctoral advisors of Nobel physics laureates born in Germany attend?",
     [{"where": ["?x | award received | Nobel Prize in Physics", "?x | born in | Germany",
                 "?x | doctoral advisor | ?advisor", "?advisor | educated at | ?uni"],
       "select": ["?uni", "?advisor", "?x"]}]),
    ("count", r"\b(how many|number of|count)\b",
     "How many Nobel literature laureates are women?",
     [{"where": ["?x | award received | Nobel Prize in Literature", "?x | sex or gender | female"],
       "aggregate": {"n": "count ?x"}}]),
    ("count per group", r"\b(by (country|year|decade|gender|genre|\w+)|per \w+|most common|distribution|breakdown|which \w+ has the most)\b",
     "Which universities educated the most Turing Award winners?",
     [{"where": ["?x | award received | Turing Award", "?x | educated at | ?uni"],
       "group_by": "?uni", "aggregate": {"winners": "count ?x"}, "sort": "-?winners", "limit": 10}]),
    ("average / sum / min / max", r"\b(average|mean|total|sum|combined|altogether|median|minimum|maximum)\b",
     "What is the average elevation of Swiss mountains, and how many are there?",
     [{"where": ["?m | instance of | mountain", "?m | country | Switzerland", "?m | elevation | ?h"],
       "aggregate": {"avg_m": "avg ?h", "max_m": "max ?h", "n": "count ?m"}}]),
    ("groups above a threshold", r"\b(more than|at least|over|fewer than|less than) \w+ \w+",
     "Which directors made at least 3 Best Picture winners?",
     [{"where": ["?film | award received | Academy Award for Best Picture", "?film | director | ?d"],
       "group_by": "?d", "aggregate": {"films": "count ?film"}, "filter": ["?films >= 3"], "sort": "-?films"}]),
    ("two conditions at once", r"\b(both|as well as|and also|together|in common|shared?)\b",
     "Films starring both Robert De Niro and Al Pacino",
     [{"where": ["?film | cast member | Robert De Niro", "?film | cast member | Al Pacino",
                 "?film | instance of | film"], "optional": ["?film | publication date | ?date"], "sort": "?date"}]),
    ("either condition", r"\b(either|or)\b",
     "Who won the Nobel Prize in Physics or Chemistry and was born in Poland?",
     [{"any": [["?x | award received | Nobel Prize in Physics"], ["?x | award received | Nobel Prize in Chemistry"]],
       "where": ["?x | born in | Poland"]}]),
    ("exclusion / missing", r"\b(not|never|without|except|excluding|no|but not|n't|neither)\b",
     "Countries in South America that do not border Brazil",
     [{"where": ["?c | instance of | sovereign state", "?c | continent | South America"],
       "not": ["?c | shares border with | Brazil"], "filter": ["?c != Brazil"]}]),
    ("dates and ranges", r"\b(before|after|since|between|during|in (the )?\d{4}s?|until|century|from \d{4})\b",
     "Space probes launched by NASA between 1970 and 1979",
     [{"where": ["?p | instance of | space probe", "?p | operator | NASA", "?p | P619 | ?launched"],
       "filter": ["?launched >= 1970", "?launched <= 1979"], "sort": "?launched"}]),
    ("office holders and terms", r"\b(president|prime minister|king|queen|chancellor|mayor|served|held office|term|predecessor|successor|incumbent|current)\b",
     "Chancellors of Germany with their terms",
     [{"where": ["?x | position held | Federal Chancellor of Germany | start time=?start; end time=?end"],
       "sort": "?start"}]),
    ("at a point in time", r"\b(at the time|when .* (was|were)|in office (when|during)|who was .* (in|when))\b",
     "Who was US president when the Eiffel Tower opened?",
     [{"where": ["Eiffel Tower | date of official opening | ?opened",
                 "?x | position held | President of the United States | start time=?start; end time=?end"],
       "filter": ["?start <= ?opened", "?end >= ?opened"], "select": ["?x", "?start", "?end", "?opened"]}]),
    ("value over time", r"\b(over time|history of|changed|growth|trend|by year|historical|evolution)\b",
     "How has Tokyo's population changed?",
     [{"where": ["Tokyo | population | ?pop | point in time=?date"], "sort": "?date", "select": ["?date", "?pop"]}]),
    ("compare items", r"\b(compare|versus|vs\.?|difference between|which is (bigger|larger|taller|older|longer)|than)\b",
     "Compare France, Germany and Italy by population, area and density",
     [{"where": ["?c | in | France; Germany; Italy", "?c | population | ?pop", "?c | area | ?area"],
       "compute": {"per_km2": "?pop / (?area / 1000000)"}, "sort": "-?pop"}]),
    ("compute a value", r"\b(age|old|how long|years between|ratio|density|per capita|lived|lifespan|percentage|youngest|oldest)\b",
     "Which physics laureates lived longest?",
     [{"where": ["?x | award received | Nobel Prize in Physics", "?x | date of birth | ?born",
                 "?x | date of death | ?died"],
       "compute": {"age": "?died - ?born"}, "sort": "-?age", "limit": 10}]),
    ("compare two hops", r"\b(same|different|older than|younger than|before (his|her|their)|outlived|own)\b",
     "US presidents who died in the state where they were born",
     [{"where": ["?x | position held | President of the United States", "?x | P19 | ?b", "?x | P20 | ?d",
                 "?b | P131+ | ?state", "?d | P131+ | ?state", "?state | instance of | U.S. state"],
       "select": ["?x", "?state"]}]),
    ("combine two lists", r"\b(overlap|intersection|also (won|appear|play|member)|among|out of|of (them|those|these))\b",
     "Which G20 countries are not members of NATO?",
     [{"save": "nato", "where": ["?c | member of | NATO"]},
      {"where": ["?c | member of | G20", "?c | instance of | sovereign state"], "not": ["?c | in | @nato"]}]),
    ("family tree", r"\b(grand(father|mother|parents?|children|son|daughter)|ancest|descend|sibling|brother|sister|cousin|uncle|aunt|parents?|family)\b",
     "Who are Queen Victoria's grandchildren?",
     [{"where": ["Queen Victoria | child / child | ?g"], "optional": ["?g | date of birth | ?born"], "sort": "?born"}]),
    ("most famous", r"\b(famous|popular|well[- ]known|notable|best[- ]known|prominent)\b",
     "The most famous painters from the Netherlands",
     [{"where": ["?x | occupation | painter", "?x | country of citizenship | Netherlands", "?x | sitelinks | ?fame"],
       "sort": "-?fame", "limit": 10}]),
    ("works by people from a list", r"\b(books?|novels?|songs?|albums?|paintings?|films?|movies?|works?) (by|from|of|written|directed)\b",
     "Novels by Nobel literature laureates from Japan",
     [{"save": "writers", "where": ["?a | award received | Nobel Prize in Literature", "?a | country of citizenship | Japan"]},
      {"where": ["?book | author | ?a", "?a | in | @writers", "?book | instance of | literary work"],
       "select": ["?book", "?a"]}]),
]
# questions about a link between two things use explore_wikidata instead of a plan
CONNECT = re.compile(r"\b(connect(ed|ion)?|link(ed)? (between|to)|relate[ds]? to|relationship between|degrees of)\b", re.I)

_DOCS = [tokens(f"{name} {q}") for name, _, q, _ in RECIPES]
_IDF = {w: math.log(1 + len(_DOCS) / sum(w in d for d in _DOCS)) for d in _DOCS for w in d}


def match(question: str, limit: int = 2) -> list[tuple]:
    """Closest templates: cue phrases first, word overlap with the example to break ties."""
    words, text = tokens(question), norm(question)
    scored = []
    for i, r in enumerate(RECIPES):
        cues = len({m.group(0) for m in re.finditer(r[1], text)})
        if cues:
            # generic cues ("which", "all") say less than specific ones
            weight = 0.5 if i == 0 else 2.0
            scored.append((weight * min(cues, 2) + 0.25 * sum(_IDF.get(w, 0) for w in words & _DOCS[i]), -i, r))
    return [r for *_, r in sorted(scored, key=lambda x: (-x[0], -x[1]))[:limit]]


def prompt(question: str, limit: int = 2) -> str:
    """The block added to the system prompt for this question."""
    out = [f"[{name}] {q}\nquery_wikidata {json.dumps({'steps': steps}, ensure_ascii=False)}"
           for name, _, q, steps in match(question, limit)]
    if CONNECT.search(question):
        out.insert(0, '[connection] How are Marie Curie and Niels Bohr connected?\n'
                      'explore_wikidata {"item": "Marie Curie", "to": "Niels Bohr"}')
        out = out[:limit]
    return "Worked examples close to this question (adapt the shape, not the names):\n" + "\n".join(out) if out else ""


async def check(only: str = "") -> int:
    """Run every template against the live graph; returns how many gave no rows.
    `only` picks templates by name part, or a share of them as '1/3'."""
    from .planner import query_wikidata
    part = re.fullmatch(r"(\d+)/(\d+)", only)
    chosen = RECIPES[int(part[1]) - 1::int(part[2])] if part else [r for r in RECIPES if only in r[0]]
    gate = asyncio.Semaphore(3)

    async def one(name, steps):
        async with gate:
            try:
                return name, await asyncio.wait_for(query_wikidata(steps), 75)
            except asyncio.TimeoutError:
                return name, {"error": "took over 75 s"}
    failed = 0
    for job in asyncio.as_completed([one(n, s) for n, _, _, s in chosen]):
        name, result = await job
        last = (result.get("steps") or [result])[-1]
        good = bool(last.get("rows"))
        failed += not good
        print(f"{'ok  ' if good else 'FAIL'} {name}: {last.get('rows', last)} rows", *last.get("table", [])[:4], sep="\n       ", flush=True)
        for k in ("_engine", "understood", "repaired", "coverage", "warning", "why_empty"):
            if last.get(k):
                print(f"       {k}: {last[k]}")
    print(f"{failed} failed")
    return failed


if __name__ == "__main__":
    sys.exit(bool(asyncio.run(check(" ".join(sys.argv[1:])))))
