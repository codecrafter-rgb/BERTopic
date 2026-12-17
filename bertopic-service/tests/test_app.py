"""HTTP contract tests.

Uses FastAPI's TestClient, which exercises the real request/response models
without a network hop. The clusterer is stubbed in the rejection cases so those
tests stay fast and independent of numba's JIT.
"""

from __future__ import annotations

import base64

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as service
from clusterer import ClusterError

DIMENSIONS = 16


def encoded_rows(count: int, seed: int = 3) -> list[str]:
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(count, DIMENSIONS)).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return [
        base64.b64encode(np.rint(row * 127).astype(np.int8).tobytes()).decode()
        for row in matrix
    ]


@pytest.fixture
def client() -> TestClient:
    return TestClient(service.app)


def payload(count: int = 4) -> dict:
    return {
        "runId": "run-1",
        "documents": [f"keyword {i}" for i in range(count)],
        "embeddings": {
            "encoding": "int8-base64",
            "dimensions": DIMENSIONS,
            "data": encoded_rows(count),
        },
        "stopwords": ["the"],
        "options": {"minTopicSize": 2},
    }


def test_health_reports_model_version(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    # Version is reported so a deploy that silently installed a different
    # BERTopic is visible without running a clustering job.
    assert body["modelVersion"] == "0.17.4"


def test_rejects_length_mismatch(client: TestClient):
    body = payload(count=4)
    body["documents"] = body["documents"][:3]

    response = client.post("/v1/cluster", json=body)

    assert response.status_code == 400
    assert "differ in length" in response.json()["detail"]


def test_rejects_bad_base64(client: TestClient):
    body = payload(count=3)
    body["embeddings"]["data"][1] = "!!not-base64!!"

    response = client.post("/v1/cluster", json=body)

    assert response.status_code == 400


def test_rejects_wrong_dimensions(client: TestClient):
    body = payload(count=3)
    body["embeddings"]["dimensions"] = DIMENSIONS + 4

    response = client.post("/v1/cluster", json=body)

    assert response.status_code == 400


def test_rejects_invalid_option(client: TestClient):
    body = payload()
    body["options"] = {"clusterSelectionMethod": "nonsense"}

    response = client.post("/v1/cluster", json=body)

    assert response.status_code == 400


def test_rejects_empty_documents(client: TestClient):
    body = payload()
    body["documents"] = []
    body["embeddings"]["data"] = []

    response = client.post("/v1/cluster", json=body)

    # Pydantic enforces min_length=1 before the handler runs.
    assert response.status_code == 422


def test_clusters_a_small_corpus_end_to_end(client: TestClient):
    response = client.post("/v1/cluster", json=payload(count=4))

    assert response.status_code == 200
    body = response.json()
    assert body["runId"] == "run-1"
    assert body["modelVersion"] == "0.17.4"
    assert len(body["assignments"]) == 4
    assert len(body["topics"]) >= 1
    for topic in body["topics"]:
        assert "memberIndices" in topic
        assert "labelable" in topic


def test_surfaces_cluster_errors_as_400(client: TestClient, monkeypatch):
    def boom(*_args, **_kwargs):
        raise ClusterError("synthetic failure")

    monkeypatch.setattr(service, "cluster", boom)

    response = client.post("/v1/cluster", json=payload())

    assert response.status_code == 400
    assert "synthetic failure" in response.json()["detail"]
