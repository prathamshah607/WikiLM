"""Offline tests: compiling plans, portable SPARQL, row handling, templates. Run: python -m unittest"""
import asyncio
import json
import unittest
from unittest import mock

from wikilm import engine, planner, recipes, server, tools, web
from wikilm.planner import Linked, Plan, _tidy, _top_per, link_property

planner.PROPERTIES.load()
IDS = {"Ada": "Q1", "Germany": "Q183", "Brazil": "Q155", "Nobel": "Q38104", "Nolan": "Q25191"}


async def fake_link(slots):
    known = {k: Linked(k, [v], {v: k + (", country in Europe" if v == "Q183" else "")}) for k, v in IDS.items()}
    return {t: known.get(t) or Linked(t, [planner.WORD_ITEM[planner.norm(t)][0]]) for t in slots}


def compiled(spec, sets=None, earlier=None):
    plan = Plan(spec, sets or {}, earlier)
    with mock.patch.object(planner, "link_items", fake_link):
        asyncio.run(plan.link())
    return plan, plan.sparql()


def result(*rows):
    """Fake SPARQL JSON: QIDs become item URIs, the rest literals."""
    def bind(v):
        return {"type": "uri", "value": "http://www.wikidata.org/entity/" + v} if v.startswith("Q") else \
            {"type": "literal", "value": v}
    return {"head": {"vars": []}, "results": {"bindings": [{k: bind(v) for k, v in r.items()} for r in rows]}}


class Names(unittest.TestCase):
    def test_everyday_property_words(self):
        for word, pid in {"won": "P166", "directed by": "P57", "born in": "P19", "nationality": "P27", "cast": "P161",
                          "mouth of river": "P403", "P2043": "P2043", "instance of": "P31"}.items():
            self.assertEqual(link_property(word).ids[0], pid, word)

    def test_curated_ids_exist(self):
        for pid in planner.WORDS:
            self.assertIsNotNone(planner.PROPERTIES.label(pid), pid)

    def test_unknown_property_is_an_error(self):
        with self.assertRaises(web.ToolError):
            link_property("zzqxv")


class Compile(unittest.TestCase):
    def test_hops_share_variables(self):
        _, q = compiled({"where": ["?f | director | Nolan", "?f | cast | ?a", "?a | spouse | ?s"]})
        for part in ("?f wdt:P57 wd:Q25191", "?f wdt:P161 ?a", "?a wdt:P26 ?s"):
            self.assertIn(part, q)

    def test_names_widen_and_ids_do_not(self):
        self.assertIn("wdt:P31/wdt:P279* wd:Q11424", compiled({"where": ["?f | instance of | film"]})[1])
        self.assertNotIn("P279", compiled({"where": ["?f | P31 | film"]})[1])

    def test_countries_are_current_states(self):
        q = compiled({"where": ["?c | instance of | country"]})[1]
        self.assertIn("wdt:P31 wd:Q3624078", q)
        self.assertIn("NOT EXISTS { ?c wdt:P576", q)

    def test_place_in_country_uses_country_branch(self):
        self.assertIn("wdt:P19/wdt:P17 wd:Q183", compiled({"where": ["?x | born in | Germany"]})[1])

    def test_dates_compare_by_year(self):
        q = compiled({"where": ["?x | award | Nobel", "?x | date of birth | ?b"],
                      "filter": ["?b >= 1900", "?b < 1950-06-01"]})[1]
        self.assertIn("YEAR(?b) >= 1900", q)
        self.assertIn('?b < "1950-06-01T00:00:00Z"^^xsd:dateTime', q)

    def test_names_in_filters_are_linked(self):
        q = compiled({"where": ["?c | instance of | country"], "filter": ["?c != Brazil"]})[1]
        self.assertIn("?c != wd:Q155", q)

    def test_date_arithmetic_means_years(self):
        q = compiled({"where": ["?x | award | Nobel", "?x | born | ?b", "?x | died | ?d"],
                      "compute": {"age": "?d - ?b"}})[1]
        self.assertIn("BIND(YEAR(?d) - YEAR(?b) AS ?age)", q)

    def test_qualifiers(self):
        q = compiled({"where": ["?x | position held | Nobel | start time=?s; end time=none"]})[1]
        self.assertIn("ps:P39 wd:Q38104", q)
        self.assertRegex(q, r"OPTIONAL \{ \?st0 pq:P580 +\?s \}")
        self.assertRegex(q, r"NOT EXISTS \{ \?st0 pq:P582 +\[\] \}")

    def test_aggregate_runs_over_distinct_items(self):
        q = compiled({"where": ["?m | instance of | mountain", "?m | country | ?c", "?m | elevation | ?h"],
                      "group_by": "?c", "aggregate": {"avg": "avg ?h", "n": "count ?m"}, "filter": ["?n > 3"]})[1]
        self.assertIn("(MAX(?h) AS ?h__v)", q)
        self.assertIn("(AVG(?h__v) AS ?avg)", q)
        self.assertIn("(COUNT(DISTINCT ?m) AS ?n)", q)
        self.assertGreater(q.index("FILTER(?n > 3)"), q.index("GROUP BY ?c"))

    def test_saved_sets(self):
        sets = {"top": {"key": "c", "columns": {"c": ["Q1", "Q2"], "cap": ["Q3"]}}}
        self.assertIn("VALUES ?x { wd:Q1 wd:Q2 }", compiled({"where": ["?x | in | @top", "?x | capital | ?y"]}, sets)[1])
        self.assertIn("VALUES ?x { wd:Q3 }", compiled({"where": ["?x | in | @top.cap", "?x | population | ?y"]}, sets)[1])
        with self.assertRaises(web.ToolError):
            compiled({"where": ["?x | in | @nope"]}, sets)

    def test_selective_pattern_goes_first(self):
        plan, q = compiled({"where": ["?x | instance of | human", "?x | award | Nobel"]})
        self.assertLess(q.index("wdt:P166"), q.index("wdt:P31"))
        self.assertTrue(plan.anchored)

    def test_office_holders_are_current_and_dated(self):
        plan, q = compiled({"where": ["?c | head of government | ?h"], "select": ["?c", "?cLabel", "?h"]})
        self.assertIn("NOT EXISTS { ?st0 pq:P582 [] }", q)
        self.assertEqual(plan.columns(), ["?c", "?h", "?h_since"])

    def test_misplaced_term_dates_become_qualifiers(self):
        q = compiled({"where": ["?c | head of government | ?g", "?g | start time | ?s", "?g | end time | none"]})[1]
        self.assertIn("pq:P580  ?s" if "pq:P580  ?s" in q else "pq:P580 ?s", q)
        self.assertRegex(q, r"NOT EXISTS \{ \?st0 pq:P582")
        self.assertNotIn("wdt:P580", q)

    def test_none_means_missing(self):
        q = compiled({"where": ["?x | award | Nobel", "?x | date of death | none"]})[1]
        self.assertRegex(q, r"NOT EXISTS \{ \?x wdt:P570 \?none0")

    def test_certain_names_have_no_loose_alternatives(self):
        self.assertEqual(link_property("start time").ids, ["P580"])

    def test_bad_plans_explain_themselves(self):
        for spec in ({"where": []}, {"where": ["?x director Nolan"]}, {"where": ["?x | director | Nolan"], "select": ["?zz"]},
                     {"where": ["?x | director | Nolan"], "aggregate": {"n": "count ?nope"}},
                     {"where": ["?x | director | Nolan"], "aggregate": {"n": "frobnicate ?x"}}):
            with self.assertRaises(web.ToolError):
                compiled(spec)


class Carry(unittest.TestCase):
    earlier = {"cols": ["?c", "?when"], "types": {"?when": "Time"}, "rows": [["Q1", "1889-05-15; 1889-03-31"]]}

    def test_open_variables_take_earlier_values(self):
        q = compiled({"where": ["?x | position held | Nobel | start time=?s"], "filter": ["?s <= ?when"]},
                     earlier=self.earlier)[1]
        self.assertIn('VALUES (?when) { ("1889-05-15T00:00:00Z"^^xsd:dateTime) ("1889-03-31T00:00:00Z"^^xsd:dateTime) }', q)
        self.assertNotIn("wd:Q1)", q)

    def test_step_without_constants_continues_the_rows(self):
        self.assertIn("VALUES (?c) { (wd:Q1) }", compiled({"where": ["?c | capital | ?k"]}, earlier=self.earlier)[1])

    def test_anchored_step_is_independent(self):
        self.assertNotIn("VALUES", compiled({"where": ["?c | award | Nobel"]}, earlier=self.earlier)[1])


class Fuse(unittest.TestCase):
    hop1 = {"where": ["?el | instance of | chemical element", "?el | discovered by | ?d"]}

    def test_next_hop_joins(self):
        hop2 = {"where": ["?d | award received | ?a", "?a | instance of | Nobel Prize"]}
        self.assertTrue(planner._fusible(self.hop1, hop2))
        both = planner._fuse(self.hop1, hop2)
        self.assertEqual(len(both["where"]), 4)
        self.assertTrue(planner._fusible(both, {"select": ["?el", "?d"]}))

    def test_separate_questions_stay_separate(self):
        nolan, other = {"where": ["?f | director | Nolan"]}, {"where": ["?f | director | Spielberg"]}
        self.assertFalse(planner._fusible(nolan, other))
        self.assertFalse(planner._fusible({**self.hop1, "limit": 5}, {"where": ["?d | spouse | ?s"]}))
        self.assertFalse(planner._fusible(self.hop1, {"where": ["?d | in | @x", "?d | spouse | ?s"]}))

    def test_nested_lists_and_two_hop_words(self):
        q = compiled({"where": ["?x | award | Nobel"], "optional": [["?x | country of birth | ?c"]]})[1]
        self.assertIn("?x wdt:P19/wdt:P17 ?c", q)

    def test_links_read_as_facts(self):
        path = [("Q1", None), ("Q2", ("father", True)), ("Q3", ("sibling", False))]
        self.assertEqual(planner._facts(path, {"Q1": "Ada", "Q2": "Byron", "Q3": "Augusta"}),
                         "father of Ada (Q1): Byron (Q2); sibling of Augusta (Q3): Byron")


class Rows(unittest.TestCase):
    def test_ranking_keeps_one_row_per_item(self):
        plan, _ = compiled({"where": ["?r | instance of | river", "?r | length | ?l"], "sort": "-?l"})
        self.assertEqual(_tidy([["Q1", "66"], ["Q2", "47"], ["Q1", "28"]], ["?r", "?l"], plan), [["Q1", "66"], ["Q2", "47"]])

    def test_single_varying_column_is_merged(self):
        plan, _ = compiled({"where": ["?x | award | Nobel", "?x | educated at | ?u"]})
        self.assertEqual(_tidy([["Q1", "Q5"], ["Q1", "Q6"]], ["?x", "?u"], plan), [["Q1", "Q5; Q6"]])

    def test_old_terms_are_flagged(self):
        plan, _ = compiled({"where": ["?c | head of government | ?h"]})
        self.assertIn("confirm", planner._stale(plan, ["?c", "?h_since"], [["Q1", "2001-01-01"]]))
        named, _ = compiled({"where": ["?c | head of government | ?h | start time=?s"]})
        self.assertIn("confirm", planner._stale(named, ["?c", "?s"], [["Q1", "2001-01-01"]]))
        self.assertIsNone(planner._stale(plan, ["?c", "?h_since"], [["Q1", f"{planner.date.today().year}-01-01"]]))

    def test_leaders_are_checked_against_wikipedia(self):
        async def page(title, find):
            return {"url": "u", "text": "| State | Head |\n| Congo, Democratic Republic of the | President – A | PM – B |\n"
                                        "| Congo, Republic of the | President – C |"}
        plan, _ = compiled({"where": ["?c | head of government | ?h"]})
        with mock.patch.object(tools, "wikipedia", page):
            out = asyncio.run(planner._current_leaders(plan, ["?c", "?h"], [["Democratic Republic of the Congo (Q974)", "X"],
                                                                            ["Nowhere (Q2)", "Y"]]))
        self.assertEqual(out["rows"], ["Congo, Democratic Republic of the | President – A | PM – B"])
        self.assertIn("Nowhere", out["unconfirmed"])

    def test_top_per_group(self):
        self.assertEqual(_top_per([["a", "9"], ["b", "8"], ["a", "7"]], 0, 1), [["a", "9"], ["b", "8"]])


class Engine(unittest.TestCase):
    def test_label_service_becomes_standard_sparql(self):
        q = engine.portable('SELECT ?x ?xLabel WHERE { ?x wdt:P31 wd:Q5 . SERVICE wikibase:label { bd:serviceParam '
                            'wikibase:language "en,mul" } }')
        self.assertNotIn("SERVICE", q)
        self.assertIn("rdfs:label ?xLabel_0", q)
        self.assertIn("AS ?xLabel)", q)

    def test_self_bound_labels_are_left_alone(self):
        q = engine.portable('SELECT ?g ?gLabel WHERE { ?x wdt:P136 ?g . ?g rdfs:label ?gLabel . '
                            'SERVICE wikibase:label { bd:serviceParam wikibase:language "en" } }')
        self.assertEqual(q.count("?gLabel"), 2)

    def test_blazegraph_extensions_stay_on_wdqs(self):
        self.assertIsNone(engine.portable("SELECT * { SERVICE wikibase:around { ?a wdt:P625 ?b } }"))

    def test_prefixes(self):
        q = engine.add_prefixes('SELECT * { ?x wdt:P31 wd:Q5 ; rdfs:label "a wd:x" }')
        self.assertEqual(q.count("PREFIX"), 3)

    def test_rate_limited_engine_hands_over(self):
        seen = []

        async def get(url, params, **kw):
            seen.append(url)
            if url == engine.QLEVER:
                web._cooling["qlever.dev"] = web.time.time() + 60
                raise web.ToolError("HTTP 429")
            return {"ok": 1}
        with mock.patch.object(engine, "get", get), mock.patch.dict(web._cooling, clear=True), \
                mock.patch.object(engine, "QLEVER", "https://qlever.dev/api/wikidata"):
            self.assertEqual(asyncio.run(engine.execute("SELECT 1", probe=True)), ({"ok": 1}, "WDQS"))
            asyncio.run(engine.execute("SELECT 2"))
        self.assertEqual(seen, ["https://qlever.dev/api/wikidata", web.WDQS, web.WDQS])

    def test_contact_and_token_stay_with_wikimedia(self):
        async def headers(url):
            r = web.httpx.Request("GET", url, headers={"User-Agent": "WikiLM/2.0 (me@example.org)"})
            await web._identify(r)
            return r.headers
        with mock.patch.object(web, "TOKEN", "secret"):
            other, wiki = asyncio.run(headers("https://qlever.dev/x")), asyncio.run(headers(web.WDQS))
        self.assertNotIn("example.org", other["User-Agent"])
        self.assertNotIn("Authorization", other)
        self.assertIn("Authorization", wiki)


class Repair(unittest.TestCase):
    def test_runner_up_is_tried_when_empty(self):
        async def run(query, **kw):
            return (result({"x": "Q9"}) if "wd:Q2 " in query else result()), "test"

        async def link(slots):
            return {t: Linked(t, ["Q1", "Q2"], {"Q1": "one", "Q2": "two"}) for t in slots}

        async def labels(ids, lang):
            return {}
        with mock.patch.object(planner, "link_items", link), mock.patch.object(engine, "execute", run), \
                mock.patch.object(tools, "labels", labels):
            out = asyncio.run(planner.query_wikidata([{"where": ["?x | P57 | Somebody"]}]))["steps"][0]
        self.assertEqual(out["rows"], 1)
        self.assertIn("read as two (Q2)", out["repaired"])


class Templates(unittest.TestCase):
    def test_every_template_compiles(self):
        async def link(slots):
            return {t: Linked(t, ["Q1"], {"Q1": t}) for t in slots}
        for name, _, _, steps in recipes.RECIPES:
            sets = {}
            for s in steps:
                plan = Plan(s, sets)
                with mock.patch.object(planner, "link_items", link):
                    asyncio.run(plan.link())
                self.assertIn("SELECT", plan.sparql(), name)
                if s.get("save"):
                    sets[s["save"]] = {"key": "k", "columns": {"k": ["Q1"]}}

    def test_routing(self):
        for q, want in {"What are the 10 longest rivers in Asia?": "sort / top N",
                        "How many films did Kubrick direct?": "count",
                        "What is the largest city in each country of the EU?": "best in each group",
                        "Who are the grandchildren of Charlemagne?": "family tree",
                        "Countries in Europe that are not in NATO": "exclusion / missing"}.items():
            self.assertIn(want, [r[0] for r in recipes.match(q)], q)
        self.assertIn("explore_wikidata", recipes.prompt("How is Bach connected to Brahms?"))


class Server(unittest.TestCase):
    def test_request_fits_the_free_tier(self):
        for q in ("How many?", "Show me photos of the capitals of the 5 largest countries and who leads each of them"):
            turn = server.Turn([{"role": "user", "content": q}])
            self.assertLess(server.tokens(turn.system) + turn.overhead, 3400)

    def test_long_tables_are_cut_by_rows(self):
        rows = ["x | y", *(f"Somebody Called {i} (Q{i}) | {i}" for i in range(25))]
        text = server.fit_result("query_wikidata", {"steps": [{"rows": 60, "table": rows}]}, 200)
        step = json.loads(text)["steps"][0]
        self.assertLess(len(step["table"]), 26)
        self.assertIn(f"{len(step['table']) - 1} of 60 rows", step["note"])

    def test_newest_result_is_squeezed_last(self):
        turn = server.Turn([{"role": "user", "content": "q"}])
        rows = ["c | h", *(f"Country Number {i} (Q{i}) | Leader {i} (Q9{i})" for i in range(5))]
        for i in range(4):
            call = {"id": str(i), "name": "wikipedia" if i < 3 else "query_wikidata", "args": "{}"}
            turn.add_calls("", [call])
            turn.add_result(call, {"text": "x " * 2500} if i < 3 else {"steps": [{"rows": 5, "table": rows}]})
        last = json.loads(turn.messages(3400)[-1]["content"])
        self.assertEqual(len(last["steps"][0]["table"]), 6)

    def test_follow_up_gets_the_last_table(self):
        turn = server.Turn([{"role": "user", "content": "show images of all these"}],
                           {"uni": ["Q1", "Q1", "nonsense"], "pop": [], "a b": ["Q2"]})
        self.assertEqual(turn.sets["prev"]["columns"], {"uni": ["Q1"], "ab": ["Q2"]})
        self.assertIn('{"from_set": "@prev.uni"}', turn.history[-1]["content"])
        turn = server.Turn([{"role": "user", "content": "images of these universities"}], {"advisor": ["Q1"], "university": ["Q2"]})
        self.assertIn('"@prev.university"', turn.history[-1]["content"])
        turn = server.Turn([{"role": "user", "content": "Who painted Guernica?"}], {"uni": ["Q1"]})
        self.assertNotIn("@prev", turn.history[-1]["content"])

    def test_empty_model_answer_still_shows_rows(self):
        turn = server.Turn([{"role": "user", "content": "q"}])
        turn.add_result({"id": "1", "name": "query_wikidata", "args": "{}"},
                        {"steps": [{"rows": 1, "table": ["a | b", "X (Q1) | 2"]}]})
        self.assertIn("| X (Q1) | 2 |", server.plain_answer(turn))

    def test_model_never_sees_internals(self):
        view = server.for_model("query_wikidata", {"steps": [{"rows": 1, "table": ["x"], "_sparql": "q", "_table": {}}]})
        self.assertNotIn("_", json.dumps(view))

    def test_model_cannot_pass_sets(self):
        async def spy(steps, sets=None):
            return sets
        with mock.patch.dict(tools.FUNCTIONS, {"query_wikidata": spy}):
            self.assertEqual(asyncio.run(tools.call("query_wikidata", {"steps": [], "sets": {"a": 1}}, {"real": 1})), {"real": 1})


if __name__ == "__main__":
    unittest.main()
