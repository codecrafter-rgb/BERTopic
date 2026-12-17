"""Tests for the clustering contract.

Two things are being pinned here, and they are the two that were wrong in the
library's defaults for this use case:

  * `min_samples` must default to 1, not `min_cluster_size`. On keyword data
    (clusters of 2-5 queries) the library default sends most of the corpus to
    the noise bucket.
  * The pipeline must be deterministic. BERTopic's own UMAP construction omits
    `random_state`, so two runs over identical vectors disagree.

The remaining tests cover the wire contract: int8 decoding and the shape the
TypeScript client expects back.

Run with: python -m pytest tests/ -q
"""

from __future__ import annotations

import base64

import numpy as np
import pytest

from clusterer import (
    ClusterError,
    ClusterOptions,
    cluster,
    decode_int8_vectors,
)

DIMENSIONS = 32


def make_corpus(groups: int = 3, per_group: int = 8, seed: int = 7):
    """Synthetic clusters: one tight blob of vectors per topic."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(groups, DIMENSIONS)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    documents: list[str] = []
    vectors: list[np.ndarray] = []
    vocabulary = [
        ["kitchen", "remodel", "cost", "budget"],
        ["backlink", "outreach", "link", "domain"],
        ["schema", "markup", "structured", "data"],
    ]

    for group in range(groups):
        words = vocabulary[group % len(vocabulary)]
        for index in range(per_group):
            documents.append(f"{words[0]} {words[1]} {words[2]} variant{index}")
            vectors.append(centers[group] + rng.normal(scale=0.02, size=DIMENSIONS))

    matrix = np.array(vectors, dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return documents, matrix


def encode_int8(matrix: np.ndarray) -> list[str]:
    """Mirror of the app's quantisation: L2-normalise, scale by 127, round."""
    normalised = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    scaled = np.clip(normalised, -1, 1) * 127
    return [
        base64.b64encode(np.rint(row).astype(np.int8).tobytes()).decode()
        for row in scaled
    ]


class TestDecodeInt8Vectors:
    def test_round_trips_to_unit_vectors(self):
        _, matrix = make_corpus(groups=1, per_group=3)
        decoded = decode_int8_vectors(encode_int8(matrix), DIMENSIONS)

        assert decoded.shape == (3, DIMENSIONS)
        norms = np.linalg.norm(decoded, axis=1)
        # Renormalised after dequantisation, so cosine is a plain dot product.
        np.testing.assert_allclose(norms, np.ones(3), atol=1e-5)

    def test_preserves_direction(self):
        _, matrix = make_corpus(groups=1, per_group=1)
        decoded = decode_int8_vectors(encode_int8(matrix), DIMENSIONS)

        cosine = float(np.dot(decoded[0], matrix[0]))
        assert cosine > 0.99

    def test_rejects_wrong_width(self):
        _, matrix = make_corpus(groups=1, per_group=1)
        with pytest.raises(ClusterError, match="expected"):
            decode_int8_vectors(encode_int8(matrix), DIMENSIONS + 1)

    def test_rejects_invalid_base64(self):
        with pytest.raises(ClusterError, match="base64"):
            decode_int8_vectors(["not-valid-base64!!"], DIMENSIONS)

    def test_rejects_empty(self):
        with pytest.raises(ClusterError, match="empty"):
            decode_int8_vectors([], DIMENSIONS)


class TestClusterOptions:
    def test_defaults_suit_keyword_data(self):
        options = ClusterOptions.from_payload(None)
        # The two library defaults that are wrong here.
        assert options.min_topic_size == 3
        assert options.min_samples == 1
        assert options.cluster_selection_method == "leaf"
        assert options.random_state == 42

    def test_reads_camel_case_payload(self):
        options = ClusterOptions.from_payload(
            {
                "minTopicSize": 5,
                "minSamples": 3,
                "nNeighbors": 20,
                "nGramRange": [1, 3],
                "clusterSelectionMethod": "eom",
            }
        )
        assert options.min_topic_size == 5
        assert options.min_samples == 3
        assert options.n_neighbors == 20
        assert options.n_gram_range == (1, 3)
        assert options.cluster_selection_method == "eom"

    def test_rejects_bad_selection_method(self):
        with pytest.raises(ClusterError):
            ClusterOptions.from_payload({"clusterSelectionMethod": "bogus"})

    def test_rejects_non_positive_sizes(self):
        with pytest.raises(ClusterError):
            ClusterOptions.from_payload({"minTopicSize": 0})

    def test_rejects_bad_ngram_shape(self):
        with pytest.raises(ClusterError):
            ClusterOptions.from_payload({"nGramRange": [1]})


class TestCluster:
    def test_finds_the_synthetic_groups(self):
        documents, matrix = make_corpus(groups=3, per_group=8)
        result = cluster(
            documents, matrix, stopwords=[], options=ClusterOptions()
        )

        non_noise = [t for t in result.topics if not t["isOutlier"]]
        assert len(non_noise) >= 2, f"expected multiple topics, got {result.topics}"
        assert len(result.assignments) == len(documents)

    def test_is_deterministic_across_runs(self):
        documents, matrix = make_corpus(groups=3, per_group=8)

        first = cluster(documents, matrix, [], ClusterOptions())
        second = cluster(documents, matrix, [], ClusterOptions())

        # The whole reason random_state is set explicitly on UMAP: without it
        # these two disagree and the snapshot stops being reproducible.
        assert [a["topicId"] for a in first.assignments] == [
            a["topicId"] for a in second.assignments
        ]

    def test_small_corpus_returns_singletons_rather_than_noise(self):
        documents, matrix = make_corpus(groups=1, per_group=3)
        result = cluster(documents, matrix, [], ClusterOptions(min_topic_size=3))

        # Below min_topic_size * 2 there is nothing for HDBSCAN to find consensus
        # on; letting it run would return one noise bucket, which reads in the UI
        # as a failure rather than as thin data.
        assert len(result.topics) == 3
        assert all(not t["isOutlier"] for t in result.topics)
        assert result.params["degenerate"] == "too-few-documents"

    def test_singleton_topics_are_not_labelable(self):
        documents, matrix = make_corpus(groups=1, per_group=2)
        result = cluster(documents, matrix, [], ClusterOptions(min_topic_size=3))

        # c-TF-IDF on a one-document topic echoes that document back; the app
        # falls back to the keyword itself.
        assert all(t["labelable"] is False for t in result.topics)

    def test_every_document_appears_in_exactly_one_topic(self):
        documents, matrix = make_corpus(groups=3, per_group=8)
        result = cluster(documents, matrix, [], ClusterOptions())

        seen = [index for t in result.topics for index in t["memberIndices"]]
        assert sorted(seen) == list(range(len(documents)))

    def test_assignments_match_topic_membership(self):
        documents, matrix = make_corpus(groups=3, per_group=8)
        result = cluster(documents, matrix, [], ClusterOptions())

        by_index = {a["index"]: a["topicId"] for a in result.assignments}
        for topic in result.topics:
            for index in topic["memberIndices"]:
                assert by_index[index] == topic["topicId"]

    def test_probabilities_are_bounded(self):
        documents, matrix = make_corpus(groups=3, per_group=8)
        result = cluster(documents, matrix, [], ClusterOptions())

        for assignment in result.assignments:
            assert 0.0 <= assignment["probability"] <= 1.0

    def test_rejects_length_mismatch(self):
        documents, matrix = make_corpus(groups=1, per_group=2)
        with pytest.raises(ClusterError, match="differ in length"):
            cluster(documents[:-1], matrix, [], ClusterOptions())

    def test_rejects_empty_corpus(self):
        with pytest.raises(ClusterError, match="empty"):
            cluster([], np.zeros((0, DIMENSIONS), dtype=np.float32), [], ClusterOptions())

    def test_survives_a_corpus_with_no_outliers(self):
        """`reduce_outliers` raises when HDBSCAN assigned no -1 labels.

        That is a *good* outcome — a cleanly separated corpus — but BERTopic
        signals it with `ValueError("No outliers to reduce.")`. Unguarded, this
        surfaced as HTTP 500 and the app silently fell back to UPGMA, so the
        feature would have appeared to do nothing on exactly the data where it
        works best.

        Found by an end-to-end wire check against a running service; neither
        unit suite covered it because both stopped short of a real HTTP call.
        """
        documents, matrix = make_corpus(groups=3, per_group=8)

        result = cluster(
            documents,
            matrix,
            [],
            ClusterOptions(reduce_outliers="embeddings", min_topic_size=3),
        )

        assert len(result.topics) > 0
        # The synthetic groups are well separated, so HDBSCAN is expected to
        # produce no noise here — which is precisely the path that used to throw.
        assert all(-1 not in t["memberIndices"] for t in result.topics)
        assert sorted(
            index for t in result.topics for index in t["memberIndices"]
        ) == list(range(len(documents)))
