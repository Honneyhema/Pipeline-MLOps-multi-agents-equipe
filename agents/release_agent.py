"""Agent Release : promotion registre, build image Docker, déploiement Kubernetes,
test de fumée et rollback automatique en cas d'échec.

Préconditions vérifiées :
- sections data, training, qa et gate présentes ;
- gate["decision"] == "promote" ;
- approval["status"] == "approved" ;
- empreinte dataset_hash cohérente entre training et data.
"""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.contract import (
    BUCKET_REGISTRY,
    AgentError,
    PipelineState,
    make_decision,
    registry_prefix,
)
from core.registry import clear_production, parse_uri, read_production, write_production
from core.storage import list_keys, read_bytes, read_json, write_bytes, write_json

AGENT = "release"
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def next_version(dataset: str, keys: list[str]) -> str:
    """v1, v2... : le plus grand numéro déjà présent dans le registre, plus un."""
    found = {int(m.group(1)) for k in keys if (m := re.match(rf"^{re.escape(dataset)}/v(\d+)/", k))}
    return f"v{max(found, default=0) + 1}"


def build_schema(profile: dict, target: str, task_type: str) -> dict:
    """Colonnes d'entrée attendues : lues par l'API de serving."""
    features = [
        {"name": name, "kind": info["kind"], "dtype": info["dtype"]}
        for name, info in profile["columns"].items()
    ]
    return {"target": target, "task_type": task_type, "features": features}


def _sample_record_from_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Construit un enregistrement minimal cohérent avec schema.json pour le smoke test."""
    record: dict[str, Any] = {}
    for feat in schema.get("features", []):
        name = feat.get("name")
        if not name:
            continue
        kind = str(feat.get("kind", "")).lower()
        dtype = str(feat.get("dtype", "")).lower()
        if "int" in dtype:
            record[name] = 1
        elif "float" in dtype or kind in ("numeric", "continuous", "number"):
            record[name] = 1.0
        elif "bool" in dtype:
            record[name] = False
        else:
            record[name] = "sample"
    return record


def _run_cmd(args: list[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        args,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        stdout = (proc.stdout or "").strip()
        raise RuntimeError(
            f"Commande échouée ({proc.returncode}) : {' '.join(args)}\n"
            f"stdout: {stdout}\nstderr: {stderr}"
        )
    return proc


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_port(port: int, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return
        except OSError:
            time.sleep(0.3)
    raise RuntimeError(f"Port local {port} non joignable après {timeout_s}s.")


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 10.0) -> tuple[int, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return exc.code, body


def _run_smoke_test(k8s_service: str, k8s_namespace: str, schema: dict[str, Any]) -> dict[str, Any]:
    """Vérifie /health, /schema et /predict (valide + 422) via port-forward K8s."""
    port = _free_local_port()
    pf_cmd = ["kubectl", "port-forward", f"svc/{k8s_service}", f"{port}:80"]
    if k8s_namespace:
        pf_cmd.extend(["-n", k8s_namespace])

    proc = subprocess.Popen(
        pf_cmd,
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_port(port, timeout_s=20.0)
        base = f"http://127.0.0.1:{port}"

        st_health, health = _http_json(f"{base}/health")
        if st_health != 200 or not isinstance(health, dict) or not health.get("model_loaded"):
            raise RuntimeError(f"Smoke test /health échoué (status={st_health}, body={health})")

        st_schema, got_schema = _http_json(f"{base}/schema")
        if st_schema != 200 or not isinstance(got_schema, dict):
            raise RuntimeError(f"Smoke test /schema échoué (status={st_schema})")

        sample = _sample_record_from_schema(got_schema if got_schema.get("features") else schema)
        st_pred, pred_res = _http_json(f"{base}/predict", payload={"records": [sample]})
        if st_pred != 200 or not isinstance(pred_res, dict) or pred_res.get("count", 0) < 1:
            raise RuntimeError(f"Smoke test /predict échoué (status={st_pred}, body={pred_res})")

        st_bad, _ = _http_json(f"{base}/predict", payload={"records": [{}]})
        if st_bad != 422:
            raise RuntimeError(f"Smoke test /predict 422 attendu, reçu {st_bad}")

        return {
            "health_status": health.get("status"),
            "predictions_count": pred_res.get("count"),
            "missing_columns_status": st_bad,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def _rollback(
    dataset: str,
    previous_prod: dict[str, Any] | None,
    k8s_enabled: bool,
    k8s_deployment: str,
    k8s_container: str,
    k8s_namespace: str,
    reason: str,
) -> dict[str, Any]:
    """Restaure l'état précédent dans le registre et/ou sur Kubernetes."""
    actions: list[str] = []
    if previous_prod:
        write_production(dataset, previous_prod)
        actions.append(f"registre restauré vers {previous_prod.get('version')}")
    else:
        try:
            clear_production(dataset)
            actions.append("aucun modèle précédent : pointeur de production supprimé du registre")
        except Exception as clr_exc:  # noqa: BLE001
            actions.append(f"échec suppression du pointeur de production : {clr_exc}")

    if k8s_enabled and previous_prod:
        ns_args = ["-n", k8s_namespace] if k8s_namespace else []
        prev_uri = previous_prod.get("model_uri")
        prev_ver = previous_prod.get("version")
        try:
            if prev_ver:
                prev_img = f"mlops-agents-api:{dataset}-{prev_ver}"
                _run_cmd(["kubectl", "set", "image", f"deployment/{k8s_deployment}", f"{k8s_container}={prev_img}", *ns_args], timeout=60)
            if prev_uri:
                _run_cmd(["kubectl", "set", "env", f"deployment/{k8s_deployment}", f"MODEL_URI={prev_uri}", *ns_args], timeout=60)
            _run_cmd(["kubectl", "rollout", "status", f"deployment/{k8s_deployment}", "--timeout=120s", *ns_args], timeout=150)
            actions.append(f"déploiement K8s restauré vers {prev_ver or prev_uri}")
        except Exception as rb_exc:  # noqa: BLE001
            actions.append(f"échec partiel rollback K8s : {rb_exc}")

    return {"reason": reason, "actions": actions}


def run(state: PipelineState) -> dict:
    """Point d'entrée de l'agent. Toute erreur devient une AgentError."""
    try:
        return _run(state)
    except AgentError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise AgentError(f"Agent Release : {type(exc).__name__} : {exc}") from exc


def _run(state: PipelineState) -> dict:
    data, training, qa = state.get("data"), state.get("training"), state.get("qa")
    gate, approval = state.get("gate"), state.get("approval")
    if not (data and training and qa and gate):
        raise AgentError("Sections data, training, qa et gate requises : release refusée.")
    if gate.get("decision") != "promote":
        raise AgentError("Le quality gate n'a pas promu ce modèle : release refusée.")
    if not approval or approval.get("status") != "approved":
        raise AgentError("Approbation humaine absente ou refusée : release refusée.")

    name = state["dataset_name"]
    bucket, key = parse_uri(training["model_uri"])
    prefix = key.rsplit("/", 1)[0]
    train_meta = read_json(bucket, f"{prefix}/training.json")
    if train_meta.get("dataset_hash") != data["dataset_hash"]:
        raise AgentError("Le modèle ne correspond plus aux données (empreintes différentes) : release refusée.")

    schema_obj = build_schema(data["profile"], data["target"], data["task_type"])
    version = next_version(name, list_keys(BUCKET_REGISTRY, f"{name}/v"))
    dest = registry_prefix(name, version)

    write_bytes(BUCKET_REGISTRY, f"{dest}/model.joblib", read_bytes(bucket, key))
    write_json(BUCKET_REGISTRY, f"{dest}/schema.json", schema_obj)

    metadata = {
        "dataset_name": name,
        "dataset_version": state.get("dataset_version", 1),
        "dataset_hash": data["dataset_hash"],
        "task_type": data["task_type"],
        "target": data["target"],
        "algorithm": training["best"]["name"],
        "params": training["best"]["params"],
        "metrics": qa["metrics"],
        "dummy_metrics": qa["dummy_metrics"],
        "git_commit": state.get("git_commit") or train_meta.get("git_commit", "inconnu"),
        "author": os.getenv("PIPELINE_AUTHOR") or approval["by"],
        "approved_by": approval["by"],
        "approved_at": approval.get("at"),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mlflow_run_id": training.get("mlflow_run_id"),
        "run_id": state.get("run_id"),
        "gate_decision": gate["decision"],
        "qa_report_uri": qa.get("report_uri"),
        "candidate_uri": training["model_uri"],
        "versions": train_meta.get("versions"),
    }
    write_json(BUCKET_REGISTRY, f"{dest}/metadata.json", metadata)

    model_uri = f"s3://{BUCKET_REGISTRY}/{dest}/model.joblib"
    previous = read_production(name)
    write_production(name, {
        "model_uri": model_uri,
        "version": version,
        "dataset_hash": data["dataset_hash"],
        "task_type": data["task_type"],
        "metrics": qa["metrics"],
        "approved_by": approval["by"],
        "approved_at": approval.get("at"),
        "run_id": state.get("run_id"),
        "previous": previous,
    })

    docker_enabled = _env_bool("RELEASE_ENABLE_DOCKER", True)
    k8s_enabled = _env_bool("RELEASE_ENABLE_K8S", True)
    smoke_enabled = _env_bool("RELEASE_SMOKE_TEST", True)

    dockerfile = os.getenv("RELEASE_DOCKERFILE", "serving/Dockerfile")
    manifest = os.getenv("RELEASE_K8S_MANIFEST", "k8s/deployment.yaml")
    k8s_deployment = os.getenv("RELEASE_K8S_DEPLOYMENT", "mlops-model-api")
    k8s_service = os.getenv("RELEASE_K8S_SERVICE", "mlops-model-api")
    k8s_container = os.getenv("RELEASE_K8S_CONTAINER", "api")
    k8s_namespace = os.getenv("RELEASE_K8S_NAMESPACE", "").strip()
    ns_args = ["-n", k8s_namespace] if k8s_namespace else []

    image_tag = f"mlops-agents-api:{name}-{version}"
    decisions = [
        make_decision(
            AGENT,
            "promotion",
            f"{name} {version} promu dans le registre",
            f"approuvé par {approval['by']} ; précédent : {previous.get('version') if previous else 'aucun'}",
        )
    ]

    try:
        if docker_enabled:
            _run_cmd(["docker", "build", "-f", dockerfile, "-t", image_tag, "."], timeout=600)
            if _env_bool("RELEASE_TAG_LATEST", False):
                _run_cmd(["docker", "tag", image_tag, "mlops-agents-api:latest"], timeout=60)
            decisions.append(
                make_decision(AGENT, "docker_build", f"Image {image_tag} construite", f"Dockerfile={dockerfile}")
            )

        if k8s_enabled:
            manifest_path = PROJECT_ROOT / manifest
            if manifest_path.exists():
                _run_cmd(["kubectl", "apply", "-f", manifest, *ns_args], timeout=120)
            if docker_enabled:
                _run_cmd(
                    ["kubectl", "set", "image", f"deployment/{k8s_deployment}", f"{k8s_container}={image_tag}", *ns_args],
                    timeout=60,
                )
            _run_cmd(
                ["kubectl", "set", "env", f"deployment/{k8s_deployment}", f"MODEL_URI={model_uri}", *ns_args],
                timeout=60,
            )
            _run_cmd(
                ["kubectl", "rollout", "status", f"deployment/{k8s_deployment}", "--timeout=180s", *ns_args],
                timeout=200,
            )
            decisions.append(
                make_decision(AGENT, "k8s_rollout", f"Déploiement {k8s_deployment} prêt ({version})", f"MODEL_URI={model_uri}")
            )

        smoke_summary: dict[str, Any] | None = None
        if smoke_enabled and k8s_enabled:
            smoke_summary = _run_smoke_test(k8s_service, k8s_namespace, schema_obj)
            decisions.append(
                make_decision(
                    AGENT,
                    "smoke_test",
                    f"Smoke test validé pour {name} {version}",
                    f"predictions={smoke_summary['predictions_count']}, missing_col={smoke_summary['missing_columns_status']}",
                )
            )

    except Exception as exc:  # noqa: BLE001
        rb = _rollback(
            dataset=name,
            previous_prod=previous,
            k8s_enabled=k8s_enabled,
            k8s_deployment=k8s_deployment,
            k8s_container=k8s_container,
            k8s_namespace=k8s_namespace,
            reason=str(exc),
        )
        raise AgentError(
            f"Échec release {name} {version} — rollback exécuté ({', '.join(rb['actions'])}) : {exc}"
        ) from exc

    strategy_parts = ["registre"]
    if docker_enabled:
        strategy_parts.append("docker")
    if k8s_enabled:
        strategy_parts.append("kubernetes")
    if smoke_enabled and k8s_enabled:
        strategy_parts.append("smoke-test+rollback")

    return {
        "release": {
            "model_version": version,
            "model_uri": model_uri,
            "image": image_tag if docker_enabled else None,
            "deployment": k8s_deployment if k8s_enabled else None,
            "smoke_test": smoke_summary,
            "strategy": " + ".join(strategy_parts),
        },
        "decisions": decisions,
    }
