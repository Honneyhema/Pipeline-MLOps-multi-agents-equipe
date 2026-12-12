"""Baseline NON agentique : le même flux, sans agents, sans contrôle, sans approbation.

Elle réutilise exactement les fonctions de core/ (nettoyage, détection de tâche, découpage
train/test, préprocesseur scikit-learn), donc elle est évaluée sur le MÊME jeu de test que
le pipeline agentique. Ce qu'elle n'a pas :
  - aucun choix d'algorithme : un seul modèle fixe (régression logistique ou Ridge) ;
  - aucune validation croisée, aucun comparatif de candidats ;
  - aucun contrôle qualité (modèle trivial, bruit, dérive, équité) ni quality gate ;
  - aucune approbation humaine : elle « déploie » toujours.

Usage :
    python -m baseline.run_pipeline wine                  # dataset déposé dans Silo
    python -m baseline.run_pipeline adult --version 1
    python -m baseline.run_pipeline --csv mon.csv --target cible
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score

from core.contract import BUCKET_RAW, AgentError, raw_key
from core.ingest import read_dataset_csv
from core.modeling import build_pipeline, train_final
from core.profiling import clean_dataframe, detect_task, profile_dataframe
from core.split import split_data

# Algorithme fixe de la baseline : le modèle linéaire de référence, sans réglage.
DEFAULT_ALGO = {"binary": "logistic_regression", "multiclass": "logistic_regression", "regression": "ridge"}
# Même métrique principale que la QA agentique (pour comparer les scores).
PRIMARY = {"binary": "f1_macro", "multiclass": "f1_macro", "regression": "rmse"}
OUTPUT_DIR = Path("artifacts") / "baseline"


def _metrics(pipe, X_test: pd.DataFrame, y_test: pd.Series, task_type: str) -> dict:
    pred = pipe.predict(X_test)
    if task_type == "regression":
        return {
            "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
            "mae": float(mean_absolute_error(y_test, pred)),
            "r2": float(r2_score(y_test, pred)),
        }
    return {
        "f1_macro": float(f1_score(y_test, pred, average="macro")),
        "accuracy": float(accuracy_score(y_test, pred)),
    }


def run_on_dataframe(
    df: pd.DataFrame,
    target: str,
    declared_task: str = "auto",
    sensitive: list[str] | None = None,
    algo: str | None = None,
    save_dir: Path | None = None,
) -> dict:
    """Exécute la baseline sur un tableau déjà chargé (fonction pure : aucun accès réseau)."""
    start = time.perf_counter()
    if target not in df.columns:
        raise AgentError(f"Colonne cible absente du dataset : {target!r}")

    clean, report = clean_dataframe(df, target, protected=sensitive or [])
    task_type, task_warnings = detect_task(clean[target], declared_task)
    warnings = list(report.get("warnings", [])) + task_warnings

    # Classes à un seul exemple : le découpage stratifié est impossible, on les retire.
    if task_type in ("binary", "multiclass"):
        counts = clean[target].value_counts()
        rare = list(counts[counts < 2].index)
        if rare:
            clean = clean[~clean[target].isin(rare)].reset_index(drop=True)
            warnings.append(f"Classes à un seul exemple retirées : {rare}")
            if declared_task == "auto":  # même logique que l'Agent Data : la tâche est redétectée
                task_type, _ = detect_task(clean[target], "auto")

    profile = profile_dataframe(clean, target)
    X_train, X_test, y_train, y_test = split_data(clean, target, task_type)

    name = algo or DEFAULT_ALGO[task_type]
    fit_start = time.perf_counter()
    pipe = train_final(X_train, y_train, task_type, {"name": name, "params": {}}, profile)
    fit_seconds = time.perf_counter() - fit_start
    metrics = _metrics(pipe, X_test, y_test, task_type)

    artifact = None
    if save_dir is not None:  # « déploiement » de la baseline : un simple fichier, sans contrôle
        import joblib

        save_dir.mkdir(parents=True, exist_ok=True)
        artifact = str(save_dir / "model.joblib")
        joblib.dump(pipe, artifact)

    return {
        "task_type": task_type,
        "algorithm": name,
        "primary_metric": PRIMARY[task_type],
        "primary_value": metrics[PRIMARY[task_type]],
        "metrics": metrics,
        "n_rows_train": int(len(X_train)),
        "n_rows_test": int(len(X_test)),
        "columns_dropped": report.get("columns_dropped", {}),
        "warnings": warnings,
        "checks_performed": 0,
        "decision": "aucune (déploie toujours)",
        "fit_seconds": round(fit_seconds, 3),
        "total_seconds": round(time.perf_counter() - start, 3),
        "artifact_path": artifact,
    }


# ---------------------------------------------------------------------------
# Lecture dans Silo (mêmes buckets et clés que le pipeline agentique)
# ---------------------------------------------------------------------------
def _read_object(bucket: str, key: str) -> bytes:
    import boto3
    from botocore.config import Config

    client = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "http://localhost:9000"),
        aws_access_key_id=os.getenv("S3_ACCESS_KEY", "minioadmin"),
        aws_secret_access_key=os.getenv("S3_SECRET_KEY", "minioadmin"),
        region_name="us-east-1",
        config=Config(
            s3={"addressing_style": "path"},
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "obj")
        client.download_file(bucket, key, path)
        with open(path, "rb") as fh:
            return fh.read()


def load_from_silo(name: str, version: int = 1) -> tuple[pd.DataFrame, dict]:
    df, _ = read_dataset_csv(_read_object(BUCKET_RAW, raw_key(name, version)))
    config = yaml.safe_load(_read_object(BUCKET_RAW, raw_key(name, version, "dataset.yaml"))) or {}
    return df, config


def run(name: str, version: int = 1, algo: str | None = None) -> dict:
    df, config = load_from_silo(name, version)
    if not config.get("target"):
        raise AgentError(f"dataset.yaml de {name} v{version} : clé « target » absente.")
    result = run_on_dataframe(
        df,
        config["target"],
        declared_task=config.get("task", "auto"),
        sensitive=config.get("sensitive_features") or [],
        algo=algo,
        save_dir=OUTPUT_DIR / name,
    )
    return {"dataset": name, "version": version, **result}


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline non agentique")
    parser.add_argument("dataset", nargs="?", help="nom du dataset dans Silo (raw-data)")
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--algo", default=None, help="forcer l'algorithme (ex. random_forest)")
    parser.add_argument("--csv", help="fichier CSV local à la place de Silo")
    parser.add_argument("--target", help="colonne cible (avec --csv)")
    args = parser.parse_args()

    if args.csv:
        if not args.target:
            parser.error("--target est obligatoire avec --csv")
        df, _ = read_dataset_csv(Path(args.csv).read_bytes())
        result = {"dataset": Path(args.csv).stem, **run_on_dataframe(df, args.target, algo=args.algo)}
    elif args.dataset:
        result = run(args.dataset, args.version, args.algo)
    else:
        parser.error("indique un dataset (Silo) ou --csv")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()