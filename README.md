# WikiLM

A chat UI where Groq models answer questions from Wikidata, Wikipedia and Wikimedia Commons, with citations.

<img width="1731" height="982" alt="image" src="https://github.com/user-attachments/assets/85ab18a7-2644-4e6a-bc92-ec1291979e53" />
<img width="1731" height="982" alt="image" src="https://github.com/user-attachments/assets/d6ea8077-c6f1-4a49-be10-148d2db3f516" />


## Run

```bash
pip install -r requirements.txt
cp .env.example .env          # set GROQ_API_KEY and WIKIMEDIA_CONTACT
python -m uvicorn wikilm.server:app --port 8000
```

Open http://127.0.0.1:8000. Chats are kept in your browser's local storage.

## What the model can use

| Tool | Source |
|---|---|
| `query_wikidata` | Multi-hop queries from short plans in plain names (see below). |
| `explore_wikidata` | How two items are connected, up to 3 hops, or which properties a class of items has. |
| `find_property` | Local index of all ~14k Wikidata properties. Rebuild with `python -m wikilm.properties`. |
| `sparql_examples` | Local cookbook of ~40 tested SPARQL patterns. |
| `search_wikidata` | Wikimedia Deutschland's hybrid keyword + vector search, with the Wikidata API as fallback. |
| `get_wikidata_entity`, `run_sparql` | Wikidata API and Query Service. |
| `wikipedia` | Finds and opens an article, or one section of it. |
| `search_commons`, `commons_file_details` | Commons search with structured-data filters (depicts, license, quality, location, size, date) and paging. Results show as a credited gallery. |

## Multi-hop queries

The model doesn't write SPARQL for most questions. It writes a plan: patterns that share variables, in plain names.
"Which universities did the doctoral advisors of German-born physics laureates attend?" becomes:

```json
{"steps": [{"where": ["?x | award received | Nobel Prize in Physics", "?x | born in | Germany",
                      "?x | doctoral advisor | ?advisor", "?advisor | educated at | ?uni"]}]}
```

`planner.py` then does the work that models get wrong:

- **Names to IDs.** Ambiguous names are settled by how often each candidate fills that slot in the graph, so
  "NASA" as an operator is the agency, not the plant genus. The result says how each name was understood.
- **Compiling.** Subclasses, places within places, SI units, qualifiers, best-ranked values, and joins ordered from the
  most selective pattern. Averages and sums count each item once.
- **Empty results.** It tries equally good readings of a name, then reports which pattern removed everything and which
  properties the remaining items do have.
- **Steps.** A step can save its result (`@top`), and later steps join on it without the rows passing through the model.
- **Honesty.** Rankings report how many items have no value. Long-running heads of state and government are checked
  against Wikipedia, because Wikidata can lag.

Queries run on [QLever](https://qlever.dev) first and on the Wikidata Query Service when QLever is rate limited or fails.
QLever is a third-party service run by the University of Freiburg; set `QLEVER_URL=` to use Wikimedia only.

### Templates

`recipes.py` has one worked example per kind of question: find a list, property of a list, sort / top N, top N then a
property of them, best in each group, chain of hops, count, count per group, averages, thresholds, both / either / not,
date ranges, office holders, at a point in time, value over time, compare, computed values, set differences, family
trees and more. The closest two are added to the prompt for each question. To add one, append it to `RECIPES`.

```bash
python -m unittest               # offline tests
python -m wikilm.recipes         # run every template live; "1/2" or a name runs some of them
```

## Benchmark

Tested on a random sample of 50 questions from the [QALD-10](https://github.com/KGQA/QALD_10) test set. 48 finished;
the other two ran out of Groq quota and are not counted.

| | Correct | Partial | Wrong |
|---|---|---|---|
| WikiLM | 33 (69%) | 2 | 13 |
| `qwen/qwen3.8-27b` alone, no tools | 24 (50%) | 6 | 18 |

- **Scoring.** Gold answers come from running each gold query today. Automatic matching gave 32 and 22 correct; 15 verdicts
  across both rows were then changed on review, each with a reason in `benchmarks/results/review.json`.
- **Misses.** In 8 of the 13, WikiLM said it couldn't find the data, often when the data was there. One was a Groq parsing
  error that it didn't retry. Four were wrong answers, three of them counts or dates.
- **Limits.** The sample is small, and the comparison is rough: WikiLM starts on `gpt-oss-120b` and falls back to other
  models, including `qwen3.8-27b`, when it hits rate limits. Median time was 60 seconds per question on a free key.

```bash
python -m benchmarks.qald10 run --n 50 --data qald_10.json      # the QALD-10 test file; resumes where it stopped
python -m benchmarks.qald10 baseline --model qwen/qwen3.8-27b   # the same questions, no tools
python -m benchmarks.qald10 score
```

## Groq limits

Free keys allow about 8,000 tokens per minute and 100 requests per day, separately for each model. A request larger than the per-minute limit is rejected, so the usable context is about 8k tokens, not the model's full window. WikiLM handles this as follows:

- Each step goes to the best model in `GROQ_MODELS` that has budget left. Later models get a smaller context.
- Large tool results are condensed for the question by a model in `GROQ_COMPRESS_MODELS`, or trimmed if none is free.
- Older results within a turn shrink, and the oldest conversation turns are dropped first.
- It waits for the per-minute window when every model is busy, and skips a model for the day once it hits a daily limit.

Each answer ends with a line showing the tokens used and the requests left today for each model.

## Files

- `wikilm/server.py`: chat API, agent loop and model chain
- `wikilm/budget.py`: token estimates, result trimming and rate-limit tracking
- `wikilm/planner.py`: plans to SPARQL, name linking, repair, connections
- `wikilm/engine.py`: runs SPARQL on QLever or the Wikidata Query Service
- `wikilm/recipes.py`: question templates
- `wikilm/web.py`: HTTP client, retries and cache
- `wikilm/tools.py`: Wikimedia tools
- `wikilm/properties.py`, `wikilm/data/properties.json`: property index
- `wikilm/sparql_examples.py`: SPARQL cookbook
- `wikilm/static/index.html`: the chat page
- `benchmarks/`: QALD-10 script, answers and reviewed verdicts

## License

Apache License 2.0. See [LICENSE](LICENSE).

`wikilm/data/properties.json` is derived from [Wikidata](https://www.wikidata.org/), whose data is available under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). Images and text shown in the app come from Wikimedia projects under their own licenses, which the gallery credits per file.
