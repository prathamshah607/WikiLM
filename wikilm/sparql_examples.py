"""Worked SPARQL patterns for Wikidata, retrieved by intent (few-shot on demand).
Every query here was run against query.wikidata.org; adapt the IDs, keep the shape."""
import math

from .properties import tokens

LABEL = 'SERVICE wikibase:label { bd:serviceParam wikibase:language "en,mul". }'

EXAMPLES = [
    # ---- lists of people
    ("List of people who received an award, with birth date (list of people, award winners, laureates)",
     "Inverse lookup on P166. Use DISTINCT; people can win twice.",
     f"""SELECT DISTINCT ?person ?personLabel ?born WHERE {{
  ?person wdt:P166 wd:Q38104; wdt:P569 ?born.
  {LABEL} }} ORDER BY ?born LIMIT 50"""),
    ("List of people by occupation and country, and gender (women physicists from India)",
     "Combine P106 occupation, P27 citizenship and P21 sex. Replace the QIDs.",
     f"""SELECT ?person ?personLabel WHERE {{
  ?person wdt:P106 wd:Q169470; wdt:P27 wd:Q668; wdt:P21 wd:Q6581072.
  {LABEL} }} LIMIT 50"""),
    ("Living people / items without a property (NOT EXISTS, MINUS, missing value)",
     "FILTER NOT EXISTS finds items lacking a statement, e.g. no date of death.",
     f"""SELECT ?person ?personLabel ?born WHERE {{
  ?person wdt:P166 wd:Q38104; wdt:P569 ?born.
  FILTER NOT EXISTS {{ ?person wdt:P570 [] }}
  {LABEL} }} ORDER BY ?born LIMIT 50"""),
    ("People born in a city or country (place of birth, multi-hop property path)",
     "P19 place of birth, then P17 country of that place: a property path wdt:P19/wdt:P17.",
     f"""SELECT ?person ?personLabel ?placeLabel WHERE {{
  ?person wdt:P106 wd:Q169470; wdt:P19 ?place. ?place wdt:P17 wd:Q183.
  {LABEL} }} LIMIT 50"""),
    ("Age at death, date arithmetic, lifespan, years between dates",
     "YEAR() differences give approximate age; dates are xsd:dateTime.",
     f"""SELECT ?person ?personLabel ?age WHERE {{
  ?person wdt:P166 wd:Q38104; wdt:P569 ?b; wdt:P570 ?d.
  BIND(YEAR(?d) - YEAR(?b) AS ?age)
  {LABEL} }} ORDER BY DESC(?age) LIMIT 10"""),
    ("Family relations: children, parents, spouses, siblings (family tree)",
     "P40 child, P22 father, P25 mother, P26 spouse, P3373 sibling.",
     f"""SELECT ?child ?childLabel ?born WHERE {{
  wd:Q9682 wdt:P40 ?child. OPTIONAL {{ ?child wdt:P569 ?born }}
  {LABEL} }} ORDER BY ?born"""),
    ("Positions held with start and end dates (office holders, presidents, qualifiers)",
     "Statement node pattern p:/ps:/pq: reads qualifiers such as P580 start and P582 end.",
     f"""SELECT ?person ?personLabel ?start ?end WHERE {{
  ?person p:P39 ?s. ?s ps:P39 wd:Q11696; pq:P580 ?start.
  OPTIONAL {{ ?s pq:P582 ?end }}
  {LABEL} }} ORDER BY DESC(?start) LIMIT 10"""),

    # ---- counting and aggregates
    ("Count items of a class (how many, number of)",
     "COUNT(DISTINCT). Counting a huge class (all humans) times out; add a filter.",
     """SELECT (COUNT(DISTINCT ?x) AS ?n) WHERE { ?x wdt:P31 wd:Q5; wdt:P166 wd:Q38104 }"""),
    ("Count grouped by a category (per country, per year, histogram, GROUP BY)",
     "GROUP BY the category, then label it. Order by the count.",
     f"""SELECT ?country ?countryLabel (COUNT(DISTINCT ?p) AS ?n) WHERE {{
  ?p wdt:P166 wd:Q38104; wdt:P27 ?country.
  {LABEL} }} GROUP BY ?country ?countryLabel ORDER BY DESC(?n) LIMIT 15"""),
    ("Average, minimum, maximum or sum of a numeric property (aggregate statistics)",
     "AVG/MIN/MAX/SUM over a filtered set.",
     """SELECT (AVG(?h) AS ?avg) (MAX(?h) AS ?max) (COUNT(?m) AS ?n) WHERE {
  ?m wdt:P31 wd:Q8502; wdt:P17 wd:Q142; wdt:P2044 ?h. }"""),
    ("Merge multiple values into one row (GROUP_CONCAT, combine, comma-separated list)",
     "GROUP_CONCAT collapses multi-valued properties. Labels must come from rdfs:label or the label service's manual mode.",
     """SELECT ?film ?filmLabel (GROUP_CONCAT(DISTINCT ?genreLabel; separator=", ") AS ?genres) WHERE {
  ?film wdt:P57 wd:Q25191; wdt:P136 ?genre.
  ?genre rdfs:label ?genreLabel FILTER(LANG(?genreLabel) IN ("en", "mul"))
  ?film rdfs:label ?filmLabel FILTER(LANG(?filmLabel) IN ("en", "mul"))
} GROUP BY ?film ?filmLabel LIMIT 30"""),

    # ---- rankings
    ("Top N by a numeric value within a region (largest, longest, tallest, highest, biggest, ranking of rivers, mountains, cities in a continent)",
     "Start from the smallest set (the region's countries), then the class. DISTINCT drops path duplicates.",
     f"""SELECT DISTINCT ?item ?itemLabel ?len WHERE {{
  ?c wdt:P30 wd:Q15. ?item wdt:P17 ?c; wdt:P31 wd:Q4022; wdt:P2043 ?len.
  {LABEL} }} ORDER BY DESC(?len) LIMIT 10"""),
    ("Top N with units normalized (heights in metres, mixed units, psn: normalized quantity)",
     "psn: + wikibase:quantityAmount gives SI-normalized values when units differ (feet vs metres).",
     f"""SELECT ?m ?mLabel ?metres WHERE {{
  ?m wdt:P31 wd:Q8502; wdt:P17 wd:Q183; p:P2044/psn:P2044/wikibase:quantityAmount ?metres.
  {LABEL} }} ORDER BY DESC(?metres) LIMIT 10"""),
    ("Most famous / popular items (rank by number of Wikipedia sitelinks)",
     "wikibase:sitelinks counts language editions: a good popularity proxy. Rank within a modest set (laureates, not all physicists).",
     f"""SELECT ?p ?pLabel ?links WHERE {{
  ?p wdt:P166 wd:Q38104; wikibase:sitelinks ?links.
  {LABEL} }} ORDER BY DESC(?links) LIMIT 10"""),
    ("Fast top N with a subquery (performance: rank first, label after)",
     "Rank inside a subquery so labels are fetched only for the final rows.",
     f"""SELECT ?city ?cityLabel ?pop WHERE {{
  {{ SELECT ?city ?pop WHERE {{ ?city wdt:P31 wd:Q1549591; wdt:P17 wd:Q668; wdt:P1082 ?pop. }}
    ORDER BY DESC(?pop) LIMIT 10 }}
  {LABEL} }} ORDER BY DESC(?pop)"""),

    # ---- time
    ("Value over time / history / time series (population by year, qualifiers point in time)",
     "Read every statement with its P585 qualifier, not just wdt:'s best value.",
     """SELECT ?year ?pop WHERE {
  wd:Q1490 p:P1082 ?s. ?s ps:P1082 ?pop; pq:P585 ?t. BIND(YEAR(?t) AS ?year) } ORDER BY ?year"""),
    ("Most recent value of a time-varying property (latest population, current)",
     "Sort statements by point in time and take the newest; preferred rank is not always the latest.",
     """SELECT ?pop ?t WHERE { wd:Q1353 p:P1082 ?s. ?s ps:P1082 ?pop; pq:P585 ?t. } ORDER BY DESC(?t) LIMIT 1"""),
    ("Filter by date range (released in a year, between dates, after, before)",
     "Compare xsd:dateTime values or use YEAR().",
     f"""SELECT ?film ?filmLabel ?date WHERE {{
  ?film wdt:P31 wd:Q11424; wdt:P57 wd:Q25191; wdt:P577 ?date.
  FILTER(?date >= "2010-01-01"^^xsd:dateTime)
  {LABEL} }} ORDER BY ?date"""),
    ("Events in a given year (earthquakes, battles, elections that happened in)",
     "Events use P585 point in time or P580 start time.",
     f"""SELECT ?e ?eLabel ?date WHERE {{
  ?e wdt:P31 wd:Q7944; wdt:P585 ?date. FILTER(YEAR(?date) = 2023)
  {LABEL} }} ORDER BY ?date LIMIT 30"""),

    # ---- joins, comparisons
    ("Compare two or more specific items side by side (VALUES, join, versus)",
     "VALUES binds a fixed list; OPTIONAL keeps rows where a value is missing.",
     f"""SELECT ?city ?cityLabel ?pop ?area WHERE {{
  VALUES ?city {{ wd:Q1490 wd:Q1353 }}
  OPTIONAL {{ ?city wdt:P1082 ?pop }} OPTIONAL {{ ?city wdt:P2046 ?area }}
  {LABEL} }}"""),
    ("Join across entities: countries with their capital and the capital's population",
     "Chain variables: country -> P36 capital -> P1082 population.",
     f"""SELECT ?country ?countryLabel ?capital ?capitalLabel ?pop WHERE {{
  ?country wdt:P463 wd:Q458; wdt:P36 ?capital. ?capital wdt:P1082 ?pop.
  {LABEL} }} ORDER BY DESC(?pop)"""),
    ("Intersection: items linked to two entities at once (films with both actors, co-authors)",
     "Repeat the property with different values on the same subject.",
     f"""SELECT ?film ?filmLabel WHERE {{
  ?film wdt:P161 wd:Q38111, wd:Q202765.
  {LABEL} }}"""),
    ("Either of two classes or conditions (UNION, OR)",
     "UNION merges alternative patterns.",
     f"""SELECT DISTINCT ?x ?xLabel WHERE {{
  {{ ?x wdt:P31 wd:Q23397 }} UNION {{ ?x wdt:P31 wd:Q4022 }}
  ?x wdt:P17 wd:Q189.
  {LABEL} }} LIMIT 30"""),
    ("Members of an organization or group, parts of a whole (member of, part of)",
     "P463 member of, P361 part of, P527 has part.",
     f"""SELECT ?m ?mLabel WHERE {{ ?m wdt:P463 wd:Q458. {LABEL} }}"""),
    ("Works by a creator (books by an author, paintings by an artist, inverse relation)",
     "Turn the relation around: ?work wdt:P50 author (P170 creator, P57 director, P175 performer).",
     f"""SELECT ?work ?workLabel ?date WHERE {{
  ?work wdt:P50 wd:Q42. OPTIONAL {{ ?work wdt:P577 ?date }}
  {LABEL} }} ORDER BY ?date LIMIT 40"""),

    # ---- classes, hierarchy
    ("All subtypes of a class / instances including subclasses (P279*, types of, kinds of)",
     "P279* walks the subclass tree. Keep it on small classes or add filters; on big ones it times out.",
     f"""SELECT ?t ?tLabel WHERE {{ ?t wdt:P279 wd:Q34379. {LABEL} }} LIMIT 50"""),
    ("What kind of thing is it / class hierarchy upwards (superclasses, is-a chain)",
     "Walk upwards with P31/P279*.",
     f"""SELECT ?c ?cLabel WHERE {{ wd:Q243 wdt:P31/wdt:P279* ?c. {LABEL} }} LIMIT 30"""),
    ("Taxonomy: parent taxa, classification of a species (biology, kingdom, family)",
     "P171 parent taxon, P105 taxon rank.",
     f"""SELECT ?t ?tLabel ?rankLabel WHERE {{ wd:Q140 wdt:P171* ?t. ?t wdt:P105 ?rank. {LABEL} }}"""),

    # ---- geography
    ("Items near a point within a radius (nearby, around coordinates, geospatial)",
     "wikibase:around with a center from an item's P625; radius in km. Use a direct class here; P279* inside it times out.",
     f"""SELECT ?place ?placeLabel ?dist WHERE {{
  wd:Q243 wdt:P625 ?c.
  SERVICE wikibase:around {{ ?place wdt:P625 ?loc. bd:serviceParam wikibase:center ?c;
    wikibase:radius "2"; wikibase:distance ?dist. }}
  ?place wdt:P31 wd:Q33506.
  {LABEL} }} ORDER BY ?dist LIMIT 20"""),
    ("Distance between two places (how far, geof:distance)",
     "geof:distance returns kilometres between two P625 coordinates.",
     """SELECT ?km WHERE { wd:Q90 wdt:P625 ?a. wd:Q64 wdt:P625 ?b. BIND(geof:distance(?a, ?b) AS ?km) }"""),
    ("Things located in a region (in a city, administrative area, recursively)",
     "P131* follows nested administrative areas.",
     f"""SELECT ?m ?mLabel WHERE {{ ?m wdt:P31 wd:Q33506; wdt:P131* wd:Q90. {LABEL} }} LIMIT 30"""),

    # ---- labels, links, identifiers
    ("Labels in other languages / multilingual names / translations",
     "Read rdfs:label directly and filter by language.",
     """SELECT ?lang ?name WHERE { wd:Q243 rdfs:label ?name. BIND(LANG(?name) AS ?lang)
  FILTER(?lang IN ("fr", "de", "ja", "hi", "ar")) }"""),
    ("Wikipedia article URL for items (sitelinks, link to Wikipedia)",
     "schema:about links articles to items; schema:isPartOf picks the wiki.",
     """SELECT ?article WHERE { ?article schema:about wd:Q243; schema:isPartOf <https://en.wikipedia.org/>. }"""),
    ("Find an item by an external identifier (IMDb ID, ISBN, ORCID, lookup by ID)",
     "Match the external-ID property value as a string.",
     f"""SELECT ?item ?itemLabel WHERE {{ ?item wdt:P345 "tt0111161". {LABEL} }}"""),
    ("Images of items (Commons file for each result, P18)",
     "P18 returns a Commons file URL; pass the file names to search_commons(files=...) to show them.",
     f"""SELECT ?p ?pLabel ?img WHERE {{ ?p wdt:P166 wd:Q38104; wdt:P18 ?img. {LABEL} }} LIMIT 10"""),
    ("Units of a quantity (what unit is the value in, quantityUnit)",
     "The statement value node holds amount and unit.",
     f"""SELECT ?amount ?unitLabel WHERE {{ wd:Q243 p:P2048/psv:P2048 ?v. ?v wikibase:quantityAmount ?amount;
  wikibase:quantityUnit ?unit. {LABEL} }}"""),
    ("Yes/no question: does a fact hold (ASK, true or false, is it the case)",
     "ASK returns a boolean.",
     """ASK { wd:Q937 wdt:P166 wd:Q38104 }"""),
    ("Text match on labels within a bounded set (contains, starts with, name filter)",
     "Filter labels only inside a small set; a regex over all of Wikidata times out. For lookups use search_wikidata.",
     """SELECT ?film ?name WHERE { ?film wdt:P57 wd:Q25191; rdfs:label ?name.
  FILTER(LANG(?name) IN ("en", "mul") && CONTAINS(LCASE(?name), "dark")) }"""),
]


_DOCS = [(tokens(t), tokens(n)) for t, n, _ in EXAMPLES]
_IDF = {w: math.log(len(EXAMPLES) / sum(w in t or w in n for t, n in _DOCS))
        for t, n in _DOCS for w in t | n}


def search(task: str, limit: int = 3) -> list[dict]:
    """Rank patterns by IDF-weighted word overlap (title words count double)."""
    qt = tokens(task)
    scored = []
    for (tt, nt), (title, note, query) in zip(_DOCS, EXAMPLES):
        s = sum(_IDF.get(w, 0) * (2 if w in tt else 1 if w in nt else 0) for w in qt)
        if s > 0:
            scored.append((s, title, note, query))
    scored.sort(key=lambda x: -x[0])
    return [{"pattern": t, "notes": n, "query": q} for _, t, n, q in scored[:limit]]
