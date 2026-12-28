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
| `find_property` | Local index of all ~14k Wikidata properties. Rebuild with `python -m wikilm.properties`. |
| `sparql_examples` | Local cookbook of ~40 tested SPARQL patterns. |
| `search_wikidata` | Wikimedia Deutschland's hybrid keyword + vector search, with the Wikidata API as fallback. |
| `get_wikidata_entity`, `run_sparql` | Wikidata API and Query Service. |
| `wikipedia` | Finds and opens an article, or one section of it. |
| `search_commons`, `commons_file_details` | Commons search with structured-data filters (depicts, license, quality, location, size, date) and paging. Results show as a credited gallery. |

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
- `wikilm/tools.py`: Wikimedia tools
- `wikilm/properties.py`, `wikilm/data/properties.json`: property index
- `wikilm/sparql_examples.py`: SPARQL cookbook
- `wikilm/static/index.html`: the chat page

## License

Apache License 2.0. See [LICENSE](LICENSE).

`wikilm/data/properties.json` is derived from [Wikidata](https://www.wikidata.org/), whose data is available under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). Images and text shown in the app come from Wikimedia projects under their own licenses, which the gallery credits per file.
