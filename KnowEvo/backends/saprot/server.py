from __future__ import annotations

import logging
import os
import time
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .predictor import DEFAULT_ADAPTER_MODEL_ID, SaProtSolubilityPredictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


class PredictRequest(BaseModel):
    sequence: str = Field(..., description="Protein sequence using canonical amino acids.")


class PredictResponse(BaseModel):
    sequence: str
    saprot_sequence: str
    predicted_class: int
    predicted_label: str
    soluble_probability: float
    insoluble_probability: float
    logits: list[float]
    device: str
    dtype: str
    base_model_id: str
    adapter_model_id: str
    max_length: int


@lru_cache(maxsize=1)
def get_predictor() -> SaProtSolubilityPredictor:
    return SaProtSolubilityPredictor(
        adapter_model_id=os.environ.get("SAPROT_ADAPTER_MODEL_ID", DEFAULT_ADAPTER_MODEL_ID),
        base_model_id=os.environ.get("SAPROT_BASE_MODEL_ID"),
        device=os.environ.get("SAPROT_DEVICE"),
    )


app = FastAPI(title="SaProt Solubility 650M", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    predictor = get_predictor()
    return {
        "status": "ok",
        "adapter_model_id": predictor.adapter_model_id,
        "base_model_id": predictor.base_model_id,
        "device": predictor.device,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    seq_len = len(request.sequence)
    logger.info("Received /predict request: seq_len=%d", seq_len)
    t0 = time.perf_counter()
    prediction = get_predictor().predict(request.sequence)
    elapsed = time.perf_counter() - t0
    logger.info(
        "Processed /predict request: seq_len=%d  process_time=%.3fs  soluble_prob=%.4f",
        seq_len,
        elapsed,
        prediction.soluble_probability,
    )
    return PredictResponse(**prediction.to_dict())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "KnowEvo.backends.saprot.server:app",
        host=os.environ.get("SAPROT_HOST", "0.0.0.0"),
        port=int(os.environ.get("SAPROT_PORT", "8011")),
    )
