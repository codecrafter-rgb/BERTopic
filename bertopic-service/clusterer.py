"""BERTopic assembly for SEO keyword clustering.

The app already owns the expensive parts of a BERTopic pipeline: it classifies
each query with an LLM and embeds the enriched text with OpenAI. What it lacks is
the middle: dimensionality reduction and density-based clustering that can find
topics of *different* sizes, plus a representation step that labels a group from
its own vocabulary instead of borrowing one member's classification.

So this module supplies embeddings rather than computing them, and takes its
stopword list from the caller for the same reason the app's WDF-IDF path does:
one stopword source of truth, or c-TF-IDF labels and term targets drift apart.

Two defaults are overridden deliberately, both documented at their call site:

  * `random_state` on UMAP. BERTopic's own default UMAP construction omits it,
    which makes topic assignment differ between identical runs.
  * `min_samples` on HDBSCAN. Left at its default it equals `min_cluster_size`,
    which on keyword data (clusters of 2-5 queries) assigns most of the corpus
    to the noise bucket.

Everything else is passed through from the request so the app can tune without a
redeploy of this service.
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Sequence

import numpy as np

if TYPE_CHECKING:
    # Type-only. The runtime import happens inside `_load_backend()` so that an
    # idle container does not pay for it — see the note there.
    from bertopic import BERTopic

# int8 vectors are stored by the app as one byte per dimension, scaled by 127 and
# L2-normalised before quantisation (see `embeddingInt8.ts`). Dividing by the same
# constant restores a unit vector, so cosine similarity is a plain dot product.
INT8_SCALE = 127.0

# Cached handles for the lazily-imported backend.
_BACKEND: dict[str, Any] | None = None


def is_backend_loaded() -> bool:
    """Whether the clustering stack has been imported.

    Exposed so `/health` can distinguish a fresh container (~120 MB) from one that
    has served a request and is carrying the full stack (~330 MB).
    """
    return _BACKEND is not None


def _load_backend() -> dict[str, Any]:
    """Import the clustering stack on first use, not at module load.

    Measured on this image: importing `bertopic` (which pulls umap, hdbscan and
    numba) takes resident memory from ~110 MB to ~324 MB. An idle container serves
    only `/health`, which touches none of it, so paying that at startup means a
    service sitting at 330 MB to answer one boolean.

    Deferring it moves the cost to the first clustering request, where it is
    already hidden behind numba's JIT warm-up. The trade is a slightly slower
    first request in exchange for ~210 MB of idle RSS, which is the difference
    between a small Railway instance and a large one.

    Import failures surface here rather than at container start, so a broken
    dependency shows up as a 500 on the first request instead of a crash loop —
    acceptable because the app falls back to UPGMA when this service fails.
    """
    global _BACKEND
    if _BACKEND is not None:
        return _BACKEND

    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    _BACKEND = {
        "BERTopic": BERTopic,
        "HDBSCAN": HDBSCAN,
        "CountVectorizer": CountVectorizer,
        "UMAP": UMAP,
    }
    return _BACKEND


class ClusterError(Exception):
    """A request that cannot be satisfied, as opposed to one that failed."""


@dataclass(frozen=True)
class ClusterOptions:
    min_topic_size: int = 3
    min_samples: int = 1
    n_neighbors: int = 15
    n_components: int = 5
    cluster_selection_method: Literal["eom", "leaf"] = "leaf"
    reduce_outliers: Literal["embeddings", "probabilities", "distributions"] | None = None
    n_gram_range: tuple[int, int] = (1, 2)
    random_state: int = 42
    calculate_probabilities: bool = True
    top_n_words: int = 10

    @classmethod
    def from_payload(cls, payload: dict[str, Any] | None) -> "ClusterOptions":
        payload = payload or {}
        n_gram = payload.get("nGramRange") or (1, 2)
        if not (isinstance(n_gram, (list, tuple)) and len(n_gram) == 2):
            raise ClusterError("options.nGramRange must be a two-element array")

        method = payload.get("clusterSelectionMethod", "leaf")
        if method not in ("eom", "leaf"):
            raise ClusterError("options.clusterSelectionMethod must be 'eom' or 'leaf'")

        reduce = payload.get("reduceOutliers")
        if reduce is not None and reduce not in ("embeddings", "probabilities", "distributions"):
            raise ClusterError("options.reduceOutliers is not a supported strategy")

        return cls(
            min_topic_size=_positive_int(payload, "minTopicSize", 3),
            min_samples=_positive_int(payload, "minSamples", 1),
            n_neighbors=_positive_int(payload, "nNeighbors", 15),
            n_components=_positive_int(payload, "nComponents", 5),
            cluster_selection_method=method,
            reduce_outliers=reduce,
            n_gram_range=(int(n_gram[0]), int(n_gram[1])),
            random_state=int(payload.get("randomState", 42)),
            calculate_probabilities=bool(payload.get("calculateProbabilities", True)),
            top_n_words=_positive_int(payload, "topNWords", 10),
        )


def _positive_int(payload: dict[str, Any], key: str, default: int) -> int:
    raw = payload.get(key, default)
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ClusterError(f"options.{key} must be an integer") from exc
    if value < 1:
        raise ClusterError(f"options.{key} must be >= 1")
    return value


def decode_int8_vectors(encoded: Sequence[str], dimensions: int) -> np.ndarray:
    """Restore unit-length float vectors from base64 int8 payloads."""
    if not encoded:
        raise ClusterError("embeddings.data is empty")

    matrix = np.empty((len(encoded), dimensions), dtype=np.float32)
    for row, value in enumerate(encoded):
        try:
            raw = base64.b64decode(value, validate=True)
        except Exception as exc:  # binascii.Error, ValueError
            raise ClusterError(f"embedding at index {row} is not valid base64") from exc
        if len(raw) != dimensions:
            raise ClusterError(
                f"embedding at index {row} has {len(raw)} bytes, expected {dimensions}"
            )
        matrix[row] = np.frombuffer(raw, dtype=np.int8).astype(np.float32) / INT8_SCALE

    # Quantisation moves a unit vector by at most ~0.5/127 per component, which
    # leaves it very slightly off the sphere. Renormalising keeps cosine = dot
    # product, which is the assumption the app's similarity maths already makes.
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


@dataclass
class ClusterResult:
    topics: list[dict[str, Any]] = field(default_factory=list)
    assignments: list[dict[str, Any]] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: int = 0


def _singleton_result(documents: Sequence[str], options: ClusterOptions, started: float) -> ClusterResult:
    """One topic per document.

    Below roughly `min_topic_size * 2` documents there is nothing for HDBSCAN to
    find consensus on, and letting it run returns a single noise bucket — which
    reads in the UI as "clustering failed" rather than "not enough data". The
    caller gets the same shape it would from a real run, so no special case
    downstream.
    """
    return ClusterResult(
        topics=[
            {
                "topicId": index,
                "terms": [],
                "memberIndices": [index],
                "isOutlier": False,
                # A one-document topic has no consensus vocabulary, so it is not
                # labelable: the app falls back to the keyword itself. This must
                # be present even here — `TopicOut` requires it, and omitting it
                # made the response model reject small corpora.
                "labelable": False,
            }
            for index in range(len(documents))
        ],
        assignments=[
            {"index": index, "topicId": index, "probability": 1.0}
            for index in range(len(documents))
        ],
        params={**options.__dict__, "nGramRange": list(options.n_gram_range), "degenerate": "too-few-documents"},
        elapsed_ms=int((time.monotonic() - started) * 1000),
    )


def cluster(
    documents: Sequence[str],
    embeddings: np.ndarray,
    stopwords: Sequence[str],
    options: ClusterOptions,
) -> ClusterResult:
    started = time.monotonic()

    if len(documents) != len(embeddings):
        raise ClusterError(
            f"documents ({len(documents)}) and embeddings ({len(embeddings)}) differ in length"
        )
    if len(documents) == 0:
        raise ClusterError("documents is empty")
    if len(documents) < options.min_topic_size * 2:
        return _singleton_result(documents, options, started)

    # Loaded here rather than at module import: ~210 MB of RSS that an idle
    # container serving /health never needs.
    backend = _load_backend()
    UMAP = backend["UMAP"]
    HDBSCAN = backend["HDBSCAN"]
    CountVectorizer = backend["CountVectorizer"]
    BERTopic = backend["BERTopic"]

    umap_model = UMAP(
        n_neighbors=min(options.n_neighbors, len(documents) - 1),
        n_components=options.n_components,
        min_dist=0.0,
        metric="cosine",
        # Not optional. BERTopic's default construction omits random_state, so two
        # runs over identical vectors produce different topic assignments and the
        # snapshot stops being reproducible.
        random_state=options.random_state,
        # Also not optional. UMAP 0.6 warns that the legacy (0.5.x) pipeline is in
        # use and that a future release will silently switch to a different
        # nearest-neighbour/init/layout implementation, which changes the
        # embeddings for identical input. Pinning it now means a dependency bump
        # cannot quietly alter every cluster in every snapshot.
        compatibility_layout=True,
    )

    hdbscan_model = HDBSCAN(
        min_cluster_size=options.min_topic_size,
        # Set explicitly. The library default equals min_cluster_size, which on
        # keyword data (real clusters of 2-5 queries) marks most of the corpus as
        # noise. 1 is the permissive end: every point is eligible as a core point.
        min_samples=options.min_samples,
        metric="euclidean",
        cluster_selection_method=options.cluster_selection_method,
        # Required for `transform()` later, and for membership probabilities.
        prediction_data=True,
    )

    vectorizer = CountVectorizer(
        ngram_range=options.n_gram_range,
        stop_words=list(stopwords) or None,
    )

    model = BERTopic(
        # We supply vectors; never let BERTopic load a sentence-transformers model.
        embedding_model=None,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer,
        calculate_probabilities=options.calculate_probabilities,
        top_n_words=options.top_n_words,
        verbose=False,
    )

    topics, probabilities = model.fit_transform(list(documents), embeddings=embeddings)

    if options.reduce_outliers:
        # HDBSCAN labels points it cannot confidently place as -1. Reassigning them
        # to their nearest topic is what the app's current UPGMA path effectively
        # does by construction (every keyword lands somewhere), so skipping this
        # would look like a regression in cluster coverage.
        #
        # Guarded because `reduce_outliers` raises `No outliers to reduce.` when
        # HDBSCAN assigned none — which is a *good* outcome, not a failure. A
        # cleanly separated corpus has no -1 labels, and without this check that
        # success would surface as a 500 and silently fall back to UPGMA.
        if -1 in topics:
            topics = model.reduce_outliers(
                list(documents),
                topics,
                strategy=options.reduce_outliers,
                embeddings=embeddings,
            )
            topics = list(topics)

    return ClusterResult(
        topics=_assemble_topics(model, topics, documents),
        assignments=_assemble_assignments(topics, probabilities),
        params={
            **options.__dict__,
            "nGramRange": list(options.n_gram_range),
            "nDocuments": len(documents),
        },
        elapsed_ms=int((time.monotonic() - started) * 1000),
    )


def _assemble_topics(
    model: BERTopic,
    topics: Sequence[int],
    documents: Sequence[str],
) -> list[dict[str, Any]]:
    by_topic: dict[int, list[int]] = {}
    for index, topic_id in enumerate(topics):
        by_topic.setdefault(int(topic_id), []).append(index)

    representations = model.get_topics()
    out: list[dict[str, Any]] = []

    for topic_id, member_indices in sorted(by_topic.items()):
        is_outlier = topic_id == -1
        terms: list[str] = []
        if not is_outlier:
            # `get_topics()` maps topic id -> [(term, c-TF-IDF weight), ...].
            terms = [term for term, _weight in representations.get(topic_id, [])]

        out.append(
            {
                "topicId": topic_id,
                "terms": terms,
                "memberIndices": member_indices,
                "isOutlier": is_outlier,
                # A group of one has no consensus vocabulary; c-TF-IDF on a single
                # document returns that document's own words, which is a label with
                # no information in it. The app falls back to the keyword itself.
                "labelable": len(member_indices) > 1 and bool(terms),
            }
        )

    return out


def _assemble_assignments(
    topics: Sequence[int],
    probabilities: Any,
) -> list[dict[str, Any]]:
    """Per-document topic and membership confidence.

    `calculate_probabilities=True` returns a matrix of shape (n_docs, n_topics),
    so the value for the assigned topic is looked up rather than assumed to be the
    maximum. With the flag off it is a per-document scalar.
    """
    matrix = np.asarray(probabilities) if probabilities is not None else None
    out: list[dict[str, Any]] = []

    for index, topic_id in enumerate(topics):
        probability = 1.0
        if matrix is not None and matrix.ndim == 2:
            column = list(_topic_column_order(topic_id, matrix.shape[1]))
            probability = float(matrix[index, column[0]]) if column else 1.0
        elif matrix is not None and matrix.ndim == 1 and index < matrix.shape[0]:
            probability = float(matrix[index])

        out.append(
            {
                "index": index,
                "topicId": int(topic_id),
                "probability": max(0.0, min(1.0, probability)),
            }
        )

    return out


def _topic_column_order(topic_id: int, columns: int) -> list[int]:
    """Column index of `topic_id` in the probability matrix.

    BERTopic orders probability columns by ascending topic id *excluding* -1, so
    outlier documents have no column of their own. Mapping by position rather than
    by id is the only way to read the right cell.
    """
    if topic_id < 0:
        return []
    if topic_id >= columns:
        return []
    return [topic_id]
