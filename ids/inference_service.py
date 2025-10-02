"""Placeholder FastAPI service for serving IDS predictions.

Expose endpoint:
    POST /predict
Body:
    {
        "features": [ ... normalized feature vector ... ],
        "metadata": {"source_ip": "...", "destination_ip": "..."}
    }

Response:
    {
        "label": "UDP",
        "probabilities": {"BENIGN": 0.02, "UDP": 0.91, ...},
        "timestamp": "..."
    }

Next steps:
- Load trained models from `ids/models/`.
- Support ensemble voting across multiple architectures.
- Emit event/log for blockchain alert service when attack probability > threshold.
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="OTI-IoT IDS Inference", version="0.1.0")


class PredictionRequest(BaseModel):
    features: list[float]
    metadata: dict[str, str] | None = None


class PredictionResponse(BaseModel):
    label: str
    probabilities: dict[str, float]
    threshold_passed: bool


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    # TODO: load real models and return inference results.
    dummy_probs = {
        "BENIGN": 0.5,
        "Portmap": 0.1,
        "NetBIOS": 0.1,
        "MSSQL": 0.1,
        "UDP": 0.1,
        "SYN": 0.1,
    }
    return PredictionResponse(label="BENIGN", probabilities=dummy_probs, threshold_passed=False)
