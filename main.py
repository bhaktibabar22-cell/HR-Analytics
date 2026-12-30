
"""Day 3 HR Employee Attrition API.
Run train.py before starting Uvicorn.
"""

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

log = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).with_name("hr-attrition.joblib")


class Features(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False
    )

    Age: int = Field(ge=18)
    MonthlyIncome: float = Field(ge=0)
    YearsAtCompany: int = Field(ge=0)
    TotalWorkingYears: int = Field(ge=0)

    Department: Literal[
        "Sales",
        "Research & Development",
        "Human Resources"
    ]

    JobRole: Literal[
        "Sales Executive",
        "Research Scientist",
        "Laboratory Technician",
        "Manufacturing Director",
        "Healthcare Representative",
        "Manager",
        "Sales Representative",
        "Research Director",
        "Human Resources"
    ]

    MaritalStatus: Literal[
        "Single",
        "Married",
        "Divorced"
    ]

    OverTime: Literal["Yes", "No"]


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[Features] = Field(min_length=1, max_length=100)


class Prediction(BaseModel):
    prediction: Literal["No", "Yes"]
    attrition_probability: float = Field(ge=0, le=1)


class BatchPrediction(BaseModel):
    predictions: list[Prediction]


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(
            "Model file not found. Run train.py first."
        )

    app.state.model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(
    title="HR Employee Attrition Prediction API",
    description="Predict employee attrition using Machine Learning",
    version="1.0"
)

app.router.lifespan_context = lifespan

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        os.getenv("FRONTEND_ORIGIN", "http://localhost:8080")
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


def infer(items: list[Features]) -> list[Prediction]:

    try:
        frame = pd.DataFrame([
            item.model_dump() for item in items
        ])

        model = app.state.model

        yes_column = list(model.classes_).index(1)

        probabilities = model.predict_proba(frame)[:, yes_column]

        return [
            Prediction(
                prediction="Yes" if score > 0.5 else "No",
                attrition_probability=float(score)
            )
            for score in probabilities
        ]

    except Exception:
        log.exception("HR attrition inference failed")
        raise HTTPException(
            status_code=500,
            detail="Prediction unavailable"
        )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: Features) -> Prediction:
    return infer([features])[0]


@app.post("/batch_predict")
def batch_predict(batch: Batch) -> BatchPrediction:
    return BatchPrediction(
        predictions=infer(batch.items)
    )
