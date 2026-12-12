"""API d'inférence générique FastAPI pour les modèles promus (S3/Silo via MODEL_URI ou fichier local)."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from core.registry import parse_uri
from core.storage import read_bytes, read_json

app = FastAPI(title="MLOps Generic Inference API", version="1.0.0")

_CACHE: dict[str, Any] = {}


class PredictRequest(BaseModel):
    records: list[dict[str, Any]] = Field(..., min_length=1)


def _model_uri() -> str:
    uri = os.getenv("MODEL_URI", "").strip()
    if not uri:
        raise RuntimeError("Variable d'environnement MODEL_URI non définie.")
    return uri


def _load_artifacts() -> dict[str, Any]:
    uri = _model_uri()
    if _CACHE.get("uri") == uri:
        return _CACHE

    if uri.startswith("s3://"):
        bucket, key = parse_uri(uri)
        model_bytes = read_bytes(bucket, key)
        prefix = key.rsplit("/", 1)[0] if "/" in key else ""
        schema_key = f"{prefix}/schema.json" if prefix else "schema.json"
        meta_key = f"{prefix}/metadata.json" if prefix else "metadata.json"
        try:
            schema = read_json(bucket, schema_key)
        except Exception:
            schema = {}
        try:
            meta = read_json(bucket, meta_key)
        except Exception:
            meta = {}
        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
            tmp.write(model_bytes)
            tmp_path = tmp.name
        try:
            model = joblib.load(tmp_path)
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    else:
        local_path = Path(uri)
        if not local_path.exists():
            raise RuntimeError(f"Artefact modèle introuvable : {local_path}")
        model = joblib.load(local_path)
        schema_path = local_path.parent / "schema.json"
        meta_path = local_path.parent / "metadata.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8")) if schema_path.exists() else {}
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    feature_names = [f["name"] for f in schema.get("features", []) if "name" in f]
    if not feature_names and hasattr(model, "feature_names_in_"):
        feature_names = [str(c) for c in model.feature_names_in_]

    bundle = {
        "uri": uri,
        "model": model,
        "schema": schema,
        "metadata": meta,
        "feature_names": feature_names,
    }
    _CACHE.clear()
    _CACHE.update(bundle)
    return _CACHE


@app.get("/health")
def health() -> dict[str, Any]:
    uri = os.getenv("MODEL_URI", "").strip()
    try:
        bundle = _load_artifacts()
        return {
            "status": "ok",
            "model_loaded": True,
            "model_uri": bundle["uri"],
            "task_type": bundle["schema"].get("task_type") or bundle["metadata"].get("task_type"),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "degraded",
            "model_loaded": False,
            "model_uri": uri or None,
            "detail": str(exc),
        }


@app.get("/schema")
def get_schema() -> dict[str, Any]:
    try:
        bundle = _load_artifacts()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "model_uri": bundle["uri"],
        "target": bundle["schema"].get("target") or bundle["metadata"].get("target"),
        "task_type": bundle["schema"].get("task_type") or bundle["metadata"].get("task_type"),
        "features": bundle["schema"].get("features", []),
        "feature_names": bundle["feature_names"],
    }


@app.post("/predict")
def predict(request: PredictRequest) -> dict[str, Any]:
    try:
        bundle = _load_artifacts()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    model = bundle["model"]
    expected = bundle["feature_names"]
    df = pd.DataFrame(request.records)

    if expected:
        missing = [col for col in expected if col not in df.columns]
        if missing:
            raise HTTPException(
                status_code=422,
                detail=f"Colonnes manquantes dans records : {missing}",
            )
        df = df[expected]

    try:
        preds = model.predict(df)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=422, detail=f"Erreur lors de la prédiction : {exc}") from exc

    predictions = preds.tolist() if hasattr(preds, "tolist") else list(preds)
    response: dict[str, Any] = {
        "model_uri": bundle["uri"],
        "count": len(predictions),
        "predictions": predictions,
    }
    if hasattr(model, "predict_proba"):
        try:
            probs = model.predict_proba(df)
            response["probabilities"] = probs.tolist() if hasattr(probs, "tolist") else list(probs)
        except Exception:  # noqa: BLE001
            pass
    return response
