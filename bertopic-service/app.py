"""HTTP surface for the BERTopic clustering service.

One endpoint, `/v1/cluster`, plus `/health`. The app owns classification,
embedding, primary-keyword selection and persistence; this service owns only the
geometry — dimensionality reduction, density clustering and c-TF-IDF labelling.

The split matters for failure behaviour: if this service is unreachable the app
falls back to its own agglomerative clustering, so nothing here is allowed to be
a hard dependency of a job that previously had none.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from clusterer import ClusterError, ClusterOptions, cluster, decode_int8_vectors

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("bertopic-service")

SERVICE_VERSION = "1.0.0"
BERTopic_MODEL_VERSION = "0.17.4"

app = FastAPI(
    title="BoomSEO BERTopic clustering",
    version=SERVICE_VERSION,
    # The app is the only caller and the payloads are large; interactive docs are
    # dead weight in a container that should stay minimal.
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


class EmbeddingsPayload(BaseModel):
    """int8 vectors, base64 per row.

    int8 rather than float32 because the app already stores them that way (one
    byte per dimension, scaled by 127). 2000 x 1024 is ~2 MB encoded instead of
    ~8 MB, which keeps the request well inside any sane body limit.
    """

    encoding: Literal["int8-base64"] = "int8-base64"
    dimensions: int = Field(gt=0)
    data: list[str]


class ClusterRequest(BaseModel):
    runId: str
    documents: list[str] = Field(min_length=1)
    embeddings: EmbeddingsPayload
    # Supplied by the caller so c-TF-IDF labels use the same stopword list as the
    # app's WDF-IDF term extraction. Two lists would drift.
    stopwords: list[str] = Field(default_factory=list)
    options: dict[str, Any] | None = None


class TopicOut(BaseModel):
    topicId: int
    terms: list[str]
    memberIndices: list[int]
    isOutlier: bool
    labelable: bool


class AssignmentOut(BaseModel):
    index: int
    topicId: int
    probability: float


class ClusterResponse(BaseModel):
    serviceVersion: str
    modelVersion: str
    runId: str
    elapsedMs: int
    params: dict[str, Any]
    topics: list[TopicOut]
    assignments: list[AssignmentOut]


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness plus the model version actually loaded.

    Reports the version rather than a bare 200 so a deploy that silently
    installed a different BERTopic is visible without running a clustering job.

    `backendLoaded` says whether the clustering stack has been imported yet. It is
    false on a freshly started container and stays false until the first request:
    the import costs ~210 MB of RSS, so it is deferred until something actually
    needs it. A true value means the container is already carrying that memory.
    """
    from clusterer import is_backend_loaded

    return {
        "status": "ok",
        "serviceVersion": SERVICE_VERSION,
        "modelVersion": BERTopic_MODEL_VERSION,
        "backendLoaded": is_backend_loaded(),
    }


@app.post("/v1/cluster", response_model=ClusterResponse)
def run_cluster(request: ClusterRequest) -> ClusterResponse:
    if len(request.documents) != len(request.embeddings.data):
        raise HTTPException(
            status_code=400,
            detail=(
                f"documents ({len(request.documents)}) and embeddings "
                f"({len(request.embeddings.data)}) differ in length"
            ),
        )

    try:
        options = ClusterOptions.from_payload(request.options)
        vectors = decode_int8_vectors(
            request.embeddings.data, request.embeddings.dimensions
        )
        result = cluster(request.documents, vectors, request.stopwords, options)
    except ClusterError as exc:
        # A rejected request, not a server fault: the app sent something the
        # service cannot honour (bad base64, wrong width, impossible option).
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - surface, do not crash the worker
        log.exception("clustering failed for run %s", request.runId)
        raise HTTPException(status_code=500, detail=f"clustering failed: {exc}") from exc

    log.info(
        "run=%s docs=%d topics=%d noise=%d elapsed=%dms",
        request.runId,
        len(request.documents),
        len([t for t in result.topics if not t["isOutlier"]]),
        sum(len(t["memberIndices"]) for t in result.topics if t["isOutlier"]),
        result.elapsed_ms,
    )

    return ClusterResponse(
        serviceVersion=SERVICE_VERSION,
        modelVersion=BERTopic_MODEL_VERSION,
        runId=request.runId,
        elapsedMs=result.elapsed_ms,
        params=result.params,
        topics=[TopicOut(**topic) for topic in result.topics],
        assignments=[AssignmentOut(**a) for a in result.assignments],
    )
