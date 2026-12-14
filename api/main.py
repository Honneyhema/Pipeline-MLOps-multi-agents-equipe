"""API de contrôle : le pont entre l'interface React et le pipeline.

Le navigateur ne peut ni lire Silo ni lancer Python : il parle à cette API, qui réutilise
l'orchestrateur (orchestrator.graph), le stockage (core.storage) et l'approbation (core.approval).

Les exécutions durent plusieurs minutes (entraînement, build Docker, Kubernetes) : elles tournent
dans un thread, l'API répond tout de suite et l'interface suit l'avancement en lisant
pipeline-runs/<run_id>/state.json que l'orchestrateur réécrit après chaque étape.

Une seule exécution à la fois (le cluster Kubernetes n'a qu'une API de modèle).

Lancer :  python -m uvicorn api.main:app --port 8080
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Literal

import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from core import storage
from core.approval import read_approval, write_approval
from core.contract import BUCKET_RAW, AgentError, raw_key
from core.ingest import read_dataset_csv, resolve_column
from core.profiling import detect_task
from core.runstore import MinioStore
from orchestrator.graph import new_run_id, resume_run, start_run

DATASET_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
RUN_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{4}$")
TASKS = ("auto", "binary", "multiclass", "regression")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "100")) * 1024 * 1024
SERVING_URL = os.getenv("SERVING_URL", "http://localhost:8000").rstrip("/")
LIST_LIMIT = 30

# Remplaçable dans les tests : agents factices à la place des vrais.
AGENTS: dict | None = None

_RUN_LOCK = threading.Lock()  # tenu pendant toute une exécution (phase A ou phase B)

app = FastAPI(title="API de contrôle du pipeline MLOps", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def _store() -> MinioStore:
    return MinioStore()


def _check_run_id(run_id: str) -> None:
    if not RUN_ID.match(run_id):
        raise HTTPException(400, f"Identifiant d'exécution invalide : {run_id!r}")


def _read_upload(file: UploadFile) -> bytes:
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Fichier trop gros (maximum {MAX_UPLOAD_BYTES // (1024 * 1024)} Mo).")
    if not data.strip():
        raise HTTPException(400, "Le fichier est vide.")
    return data


def _parse_csv(data: bytes):
    try:
        return read_dataset_csv(data)
    except AgentError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - fichier illisible : message clair, jamais de 500
        raise HTTPException(400, f"Fichier illisible : {type(exc).__name__} : {exc}") from exc


def _split_list(text: str | None) -> list[str]:
    return [p.strip() for p in (text or "").split(",") if p.strip()]


def _mark_failed(run_id: str, message: str) -> None:
    """Dernier filet de sécurité : une erreur hors du graphe ne doit pas laisser un run « RUNNING »."""
    try:
        store = _store()
        state = store.load(run_id)
        state.update({"status": "FAILED", "error": message})
        store.save(state)
    except Exception:  # noqa: BLE001
        pass


def _in_background(run_id: str, job) -> None:
    """Lance job() dans un thread ; le verrou est déjà pris par l'appelant et libéré à la fin."""
    def target() -> None:
        try:
            job()
        except Exception as exc:  # noqa: BLE001
            _mark_failed(run_id, f"{type(exc).__name__} : {exc}")
        finally:
            _RUN_LOCK.release()

    threading.Thread(target=target, name=f"run-{run_id}", daemon=True).start()


def _take_lock() -> None:
    if not _RUN_LOCK.acquire(blocking=False):
        raise HTTPException(409, "Une exécution est déjà en cours : attendez sa fin.")


def _summary(state: dict) -> dict:
    return {
        "run_id": state.get("run_id"),
        "dataset_name": state.get("dataset_name"),
        "dataset_version": state.get("dataset_version"),
        "status": state.get("status"),
        "current_step": state.get("current_step"),
        "error": state.get("error"),
        "task_type": (state.get("data") or {}).get("task_type"),
        "best_model": ((state.get("training") or {}).get("best") or {}).get("name"),
        "gate_decision": (state.get("gate") or {}).get("decision"),
        "model_version": (state.get("release") or {}).get("model_version"),
    }


# ---------------------------------------------------------------------------
# Santé
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "busy": _RUN_LOCK.locked()}


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
@app.get("/api/datasets")
def list_datasets() -> list[dict]:
    found: dict[str, set[int]] = {}
    for key in storage.list_keys(BUCKET_RAW):
        m = re.fullmatch(r"([^/]+)/v(\d+)/data\.csv", key)
        if m:
            found.setdefault(m.group(1), set()).add(int(m.group(2)))
    return [{"name": name, "versions": sorted(versions)} for name, versions in sorted(found.items())]


@app.post("/api/datasets/preview")
def preview_dataset(file: UploadFile = File(...), target: str | None = Form(None)) -> dict:
    """Lit le CSV SANS rien enregistrer : colonnes, cible proposée, tâche détectée."""
    df, info = _parse_csv(_read_upload(file))
    if df.shape[1] < 2:
        raise HTTPException(
            400, "Une seule colonne détectée : il faut au moins une variable explicative et une cible "
                 f"(séparateur détecté : {info['delimiter']!r}).")
    columns = [str(c) for c in df.columns]
    warnings = list(info["warnings"])
    if target:
        resolved, hint = resolve_column(target, columns)
        if resolved is None:
            raise HTTPException(400, f"Colonne cible {target!r} absente." + (f" {hint}" if hint else ""))
        chosen, proposed = resolved, False
    else:
        chosen, proposed = columns[-1], True
        warnings.append(f"Aucune cible indiquée : la dernière colonne ({chosen!r}) est proposée. "
                        "À confirmer.")
    detected = None
    try:
        detected, task_warnings = detect_task(df[chosen], "auto")
        warnings += task_warnings
    except AgentError as exc:
        warnings.append(str(exc))
    sample = json.loads(df.head(5).to_json(orient="records", force_ascii=False))
    return {
        "filename": file.filename,
        "rows": int(len(df)),
        "columns": columns,
        "dtypes": {str(c): str(t) for c, t in df.dtypes.items()},
        "proposed_target": chosen,
        "target_is_proposal": proposed,
        "detected_task": detected,
        "delimiter": info["delimiter"],
        "encoding": info["encoding"],
        "warnings": warnings,
        "sample": sample,
    }


@app.post("/api/datasets", status_code=201)
def upload_dataset(
    name: str = Form(...),
    target: str = Form(...),
    file: UploadFile = File(...),
    task: str = Form("auto"),
    sensitive_features: str = Form(""),
) -> dict:
    """Dépose le CSV et son dataset.yaml dans raw-data/<nom>/v<N>/ (N = version suivante)."""
    name = name.strip().lower()
    if not DATASET_NAME.match(name):
        raise HTTPException(400, "Nom invalide : lettres minuscules, chiffres, « - » ou « _ » "
                                 "(48 caractères maximum, commence par une lettre ou un chiffre).")
    if task not in TASKS:
        raise HTTPException(400, f"Type de tâche inconnu : {task!r} (attendu : {', '.join(TASKS)}).")
    data = _read_upload(file)
    df, _ = _parse_csv(data)
    columns = [str(c) for c in df.columns]
    resolved, hint = resolve_column(target, columns)
    if resolved is None:
        raise HTTPException(400, f"Colonne cible {target!r} absente." + (f" {hint}" if hint else ""))
    sensitive: list[str] = []
    for wanted in _split_list(sensitive_features):
        found, h = resolve_column(wanted, columns)
        if found is None:
            raise HTTPException(400, f"Colonne sensible {wanted!r} absente." + (f" {h}" if h else ""))
        sensitive.append(found)

    existing = [int(m.group(1)) for k in storage.list_keys(BUCKET_RAW, prefix=f"{name}/")
                if (m := re.match(rf"{re.escape(name)}/v(\d+)/", k))]
    version = max(existing, default=0) + 1
    config = {"name": name, "target": resolved, "task": task, "sensitive_features": sensitive}
    storage.write_bytes(BUCKET_RAW, raw_key(name, version), data)
    storage.write_text(BUCKET_RAW, raw_key(name, version, "dataset.yaml"),
                       yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    return {"name": name, "version": version, "config": config, "rows": int(len(df))}


# ---------------------------------------------------------------------------
# Exécutions du pipeline
# ---------------------------------------------------------------------------
class RunRequest(BaseModel):
    dataset: str
    version: int = 1
    mode: Literal["rules", "llm"] = "rules"


class DecisionRequest(BaseModel):
    status: Literal["approved", "rejected"]
    by: str
    comment: str = ""


@app.post("/api/runs", status_code=202)
def create_run(req: RunRequest) -> dict:
    if not DATASET_NAME.match(req.dataset):
        raise HTTPException(400, f"Nom de dataset invalide : {req.dataset!r}")
    if not storage.exists(BUCKET_RAW, raw_key(req.dataset, req.version)):
        raise HTTPException(404, f"Dataset introuvable : {req.dataset} v{req.version}.")
    _take_lock()
    run_id = new_run_id()
    try:
        _in_background(run_id, lambda: start_run(
            req.dataset, req.version, req.mode, agents=AGENTS, run_id=run_id))
    except Exception:
        _RUN_LOCK.release()
        raise
    # start_run écrit l'état initial tout de suite : on l'attend un instant pour que
    # l'interface puisse lire l'exécution dès la réponse.
    for _ in range(50):
        try:
            _store().load(run_id)
            break
        except AgentError:
            time.sleep(0.1)
    return {"run_id": run_id}


@app.get("/api/runs")
def list_runs() -> list[dict]:
    store = _store()
    summaries = []
    for run_id in sorted(store.list_runs(), reverse=True)[:LIST_LIMIT]:
        try:
            summaries.append(_summary(store.load(run_id)))
        except AgentError:
            continue
    return summaries


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict:
    _check_run_id(run_id)
    try:
        state = _store().load(run_id)
    except AgentError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"state": state, "approval": read_approval(run_id), "busy": _RUN_LOCK.locked()}


@app.post("/api/runs/{run_id}/decision", status_code=202)
def decide(run_id: str, req: DecisionRequest) -> dict:
    """Enregistre la décision humaine PUIS reprend l'exécution (phase B) en arrière-plan."""
    _check_run_id(run_id)
    try:
        state = _store().load(run_id)
    except AgentError as exc:
        raise HTTPException(404, str(exc)) from exc
    if state.get("status") != "WAITING_APPROVAL":
        raise HTTPException(409, f"Exécution {run_id} : statut {state.get('status')}, "
                                 "aucune approbation attendue.")
    _take_lock()
    try:
        info = write_approval(run_id, req.status, req.by, req.comment)
        _in_background(run_id, lambda: resume_run(run_id, agents=AGENTS))
    except AgentError as exc:
        _RUN_LOCK.release()
        raise HTTPException(400, str(exc)) from exc
    except Exception:
        _RUN_LOCK.release()
        raise
    return {"run_id": run_id, "approval": info}


# ---------------------------------------------------------------------------
# API du modèle déployé (relais : évite les problèmes de CORS et de port-forward côté navigateur)
# ---------------------------------------------------------------------------
def _forward(method: str, path: str, payload: Any = None) -> Any:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"{SERVING_URL}{path}", data=body, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(raw).get("detail", raw)
        except (ValueError, AttributeError):
            detail = raw
        raise HTTPException(exc.code, detail) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise HTTPException(
            503, f"API du modèle injoignable sur {SERVING_URL}. Si elle tourne dans Kubernetes, "
                 "lancez : kubectl port-forward svc/mlops-model-api 8000:80") from exc


@app.get("/api/model/health")
def model_health() -> Any:
    return _forward("GET", "/health")


@app.get("/api/model/schema")
def model_schema() -> Any:
    return _forward("GET", "/schema")


@app.post("/api/model/predict")
def model_predict(payload: dict) -> Any:
    return _forward("POST", "/predict", payload)