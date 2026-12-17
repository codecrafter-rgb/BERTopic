# bertopic-service

Topic clustering for GSC keywords. Called by the app's keyword-enrichment job
(`gscKeywordClusterJob`) when `BERT_CLUSTER_URL` is set; the app falls back to its
own agglomerative clustering when it is not.

## Division of labour

The app already classifies each query with an LLM and embeds the enriched text
with OpenAI. This service owns only the part that was missing: **geometry**.

| Concern | Owner |
| --- | --- |
| Query classification (intent, topic, entities) | app — OpenAI |
| Embeddings (`text-embedding-3-large`, 1024d, int8) | app — OpenAI |
| UMAP reduction, HDBSCAN clustering, c-TF-IDF terms | **this service** |
| Primary keyword selection | app — `primaryKeywordScore.ts` |
| `similarityToPrimary`, persistence, run ledger | app |

That split is why the service is optional. It receives vectors and returns topic
membership; it never decides which keyword represents a cluster, never writes to
the database, and never calls an LLM or embedding API. Everything it produces is
a suggestion the app maps onto the shape it already uses.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install --no-deps bertopic==0.17.4
.venv/bin/pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/python -m uvicorn app:app --port 8000
```

One venv for both runtime and tests. `requirements-dev.txt` adds only `pytest` and
`httpx`; it is installed into the same interpreter so a test run validates the
same dependency set the container will use.

## Tests

```bash
.venv/bin/python -m pytest tests/ -q
```

First run takes ~15s because numba JIT-compiles LLVM.

## No torch

`bertopic` declares `sentence-transformers` as a dependency, which pulls `torch`,
which on Linux pulls ~1.2 GB of CUDA runtime libraries. None of it is used here:
we pass `embedding_model=None` and supply vectors, so that backend is never
imported. Hence `--no-deps` plus an explicit list.

Total install: **~690 MB**, of which `bertopic` itself is 1.4 MB. The rest is the
numeric stack (`llvmlite` 173 MB, `scipy` 139 MB, `pandas` 81 MB, `plotly` 63 MB).

`plotly` is included even though nothing calls `visualize_*`. Without it BERTopic
substitutes a `MockPlotlyModule` and the failure only appears when someone
finally needs a diagnostic plot.

## Endpoint

`POST /v1/cluster`

```json
{
  "runId": "uuid",
  "documents": ["kitchen remodel cost", "..."],
  "embeddings": { "encoding": "int8-base64", "dimensions": 1024, "data": ["<b64>"] },
  "stopwords": ["the", "and"],
  "options": { "minTopicSize": 3, "minSamples": 1, "clusterSelectionMethod": "leaf" }
}
```

`documents` must be the **raw query**, not the enriched `topic | entities |
modifiers | query` text that produced the vector. c-TF-IDF labels have to be
independent evidence; feeding the classifier's own topic back in would make the
label a paraphrase of the classifier.

`stopwords` comes from the app (`getStopwordsForLanguage`) so c-TF-IDF agrees
with what the app's WDF-IDF path considers a meaningful term.

Response:

```json
{
  "modelVersion": "0.17.4",
  "topics": [
    { "topicId": 0, "terms": ["kitchen", "cost"], "memberIndices": [0, 3],
      "isOutlier": false, "labelable": true }
  ],
  "assignments": [{ "index": 0, "topicId": 0, "probability": 0.87 }]
}
```

`labelable` is false for single-member topics: c-TF-IDF on one document just
echoes that document, so the app falls back to the keyword itself.

`GET /health` returns the loaded model version, so a deploy that installed a
different BERTopic is visible without running a job.

## Determinism

Two library defaults are overridden, both for reproducibility:

- **`random_state` on UMAP.** BERTopic's own construction omits it. Without it,
  two runs over identical vectors produce different snapshots.
- **`compatibility_layout=True` on UMAP.** UMAP 0.6 warns that the legacy
  pipeline is active and that a future release will silently switch
  implementations, changing embeddings for identical input.

A third default is overridden for quality, not determinism:

- **`min_samples=1`.** The library default equals `min_cluster_size`, which on
  keyword data (real clusters of 2-5 queries) marks most of the corpus as noise.
  `min_topic_size` also defaults to 3 here rather than 10.

## Tuning

`min_topic_size` and `min_samples` are the two knobs that matter. Raise
`min_topic_size` for fewer, broader topics; lower it to surface narrow groups.
`clusterSelectionMethod: "leaf"` yields more, smaller topics than `"eom"`, which
suits a long tail.

No threshold here has been calibrated against real Search Console data yet. See
`docs/GSC_KEYWORD_CLUSTERING.md` in the app repo and the "what is unproven"
section of `.agents/plans/seo-pipeline-overview.md`.
