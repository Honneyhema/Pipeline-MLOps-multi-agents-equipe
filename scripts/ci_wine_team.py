"""Démonstration Wine dans des runners isolés, avec validation GitHub réelle."""
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import yaml
from sklearn.datasets import load_wine

from core.approval import write_approval
from core.contract import BUCKET_RAW, raw_key
from core.registry import parse_uri
from core.runstore import MinioStore
from core.storage import get_s3, read_bytes, write_bytes, write_text
from orchestrator.graph import resume_run, start_run, summarize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ci-proof"
CANDIDATE = ROOT / "ci-candidate"
DATASET = "wine-equipe-actions"
ENVIRONMENT = "mlops-deployment"
CONTEXT = "kind-equipe-wine"
NS = "wine-demo"
REVIEWERS = {"Honneyhema", "ahmatissa08", "JosueClement06"}

def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)

def jsonfile(file, obj):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def identity():
    require(os.environ["GITHUB_REPOSITORY"] == "Honneyhema/Pipeline-MLOps-multi-agents-equipe", "Dépôt non autorisé")
    require(os.environ["GITHUB_REF_NAME"] == "test/equipe-cd-wine", "Branche non autorisée")
    return {k: os.environ[k] for k in ("GITHUB_REPOSITORY", "GITHUB_SHA", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT")}

def setup_silo():
    c = get_s3()
    for _ in range(30):
        try:
            existing = {b["Name"] for b in c.list_buckets()["Buckets"]}
            break
        except Exception:
            time.sleep(2)
    else:
        raise RuntimeError("Silo indisponible.")
    for b in ("raw-data", "clean-data", "model-registry", "pipeline-runs", "mlflow"):
        if b not in existing:
            c.create_bucket(Bucket=b)

def train():
    setup_silo()
    frame = load_wine(as_frame=True).frame
    cfg = {"name": DATASET, "target": "target", "task": "multiclass"}
    write_bytes(BUCKET_RAW, raw_key(DATASET, 1), frame.to_csv(index=False).encode())
    write_text(BUCKET_RAW, raw_key(DATASET, 1, "dataset.yaml"), yaml.safe_dump(cfg))
    state = start_run(DATASET, config=cfg, notifier=lambda *a, **k: None)
    print(summarize(state), flush=True)
    info = {**identity(), "run_id": state["run_id"], "status": state["status"],
            "gate": state.get("gate"), "f1_macro": (state.get("qa") or {}).get("metrics", {}).get("f1_macro")}
    jsonfile(OUT / "gate.json", info)
    require(state["status"] == "WAITING_APPROVAL" and state["gate"]["decision"] == "promote"
            and not state.get("release"), "Le gate doit promouvoir et attendre une décision humaine.")
    bucket, key = parse_uri(state["training"]["model_uri"])
    model = read_bytes(bucket, key)
    meta = read_bytes(bucket, key.rsplit("/", 1)[0] + "/training.json")
    info.update(model_sha256=sha(model), training_sha256=sha(meta))
    jsonfile(OUT / "gate.json", info)
    jsonfile(CANDIDATE / "checkpoint.json", {"evidence": info, "state": state})
    (CANDIDATE / "model.joblib").write_bytes(model)
    (CANDIDATE / "training.json").write_bytes(meta)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            print(f"Wine : {len(frame)} lignes, F1 macro {info['f1_macro']:.4f}. "
                  f"Exécution {state['run_id']} en attente d’approbation.", file=f)

def approved_reviewer():
    rid = os.environ["GITHUB_RUN_ID"]
    repo = os.environ["GITHUB_REPOSITORY"]
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/actions/runs/{rid}/approvals",
                                headers={"Authorization": "Bearer " + os.environ["GH_TOKEN"],
                                         "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=15) as response:
        history = json.load(response)
    for row in history:
        user = (row.get("user") or {}).get("login")
        if (row.get("state", "").lower() == "approved"
                and user in REVIEWERS and user != os.environ["GITHUB_ACTOR"]
                and user != os.environ.get("GITHUB_TRIGGERING_ACTOR")
                and any(e.get("name") == ENVIRONMENT for e in row.get("environments", []))):
            return user
    raise RuntimeError("Aucune approbation humaine vérifiable pour l'environnement de ce run.")

def command(*args, **kw):
    return subprocess.run(args, check=True, cwd=ROOT, timeout=300, **kw)

def http(base, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=8) as response:
        return json.load(response)

def deploy():
    current = identity()
    reviewer = approved_reviewer()
    staged = json.loads((CANDIDATE / "checkpoint.json").read_text(encoding="utf-8"))
    state, info = staged["state"], staged["evidence"]
    require(all(info[k] == v for k, v in current.items()), "Candidat d'un autre run/commit.")
    run_id = state["run_id"]
    require(re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{4}", run_id) and run_id == info["run_id"]
            and state["dataset_name"] == DATASET and state["status"] == "WAITING_APPROVAL"
            and state["gate"]["decision"] == "promote" and not state.get("release"),
            "Candidat non éligible.")
    model = (CANDIDATE / "model.joblib").read_bytes()
    meta = (CANDIDATE / "training.json").read_bytes()
    digest = sha(model)
    require(digest == info["model_sha256"] and sha(meta) == info["training_sha256"], "Candidat altéré.")
    setup_silo()
    bucket, key = parse_uri(state["training"]["model_uri"])
    require(bucket == "model-registry" and key == f"{DATASET}/candidates/{run_id}/model.joblib",
            "Clé candidat inattendue.")
    write_bytes(bucket, key, model)
    write_bytes(bucket, key.rsplit("/", 1)[0] + "/training.json", meta)
    MinioStore().save(state)
    write_approval(run_id, "approved", reviewer, "Validation GitHub Actions : " + current["GITHUB_RUN_ID"])
    os.environ.update(RELEASE_ENABLE_DOCKER="0", RELEASE_ENABLE_K8S="0", RELEASE_SMOKE_TEST="0")
    result = resume_run(run_id, notifier=lambda *a, **k: None)
    require(result["status"] == "SUCCEEDED" and result["release"]["model_version"] == "v1",
            "L'Agent Release n'a pas publié la version approuvée.")
    run_kubernetes(current, result, reviewer, digest)

def run_kubernetes(current, result, reviewer, digest):
    run_id = result["run_id"]
    bucket, key = parse_uri(result["release"]["model_uri"])
    prefix = key.rsplit("/", 1)[0]
    model = read_bytes(bucket, key)
    require(sha(model) == digest, "Le registre ne contient pas le candidat approuvé.")
    image = "mlops-team-wine:" + current["GITHUB_SHA"][:10] + "-" + digest[:10]
    uri = "/bundle/" + digest + "/model.joblib"
    with tempfile.TemporaryDirectory(prefix="serving-wine-") as temp:
        stage = Path(temp)
        for folder in ("core", "serving"):
            shutil.copytree(ROOT / folder, stage / folder, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(ROOT / "requirements-agents.txt", stage / "requirements-agents.txt")
        d = (ROOT / "serving" / "Dockerfile").read_text(encoding="utf-8-sig")
        (stage / "Dockerfile").write_text(d.replace("FROM python:3.11-slim", "FROM python:3.12-slim")
                                         + "\nCOPY bundle /bundle\n", encoding="utf-8")
        bundle = stage / "bundle" / digest
        bundle.mkdir(parents=True)
        (bundle / "model.joblib").write_bytes(model)
        for n in ("schema.json", "metadata.json"):
            (bundle / n).write_bytes(read_bytes(bucket, prefix + "/" + n))
        command("docker", "build", "-t", image, str(stage))
    command("kind", "load", "docker-image", image, "--name", "equipe-wine")

    kube = ("kubectl", "--context", CONTEXT, "-n", NS)
    dep, svc = list(yaml.safe_load_all((ROOT / "k8s" / "deployment.yaml").read_text(encoding="utf-8-sig")))
    dep["spec"]["template"]["spec"]["automountServiceAccountToken"] = False
    container = dep["spec"]["template"]["spec"]["containers"][0]
    container.update(image=image, imagePullPolicy="Never", env=[{"name": "MODEL_URI", "value": uri}])
    for obj in (dep, svc):
        obj["metadata"]["namespace"] = NS
        obj["metadata"]["annotations"] = {"mlops.demo/run": run_id, "mlops.demo/sha256": digest}
    manifest = OUT / "deployment.yaml"
    manifest.parent.mkdir(exist_ok=True)
    manifest.write_text(yaml.safe_dump_all((dep, svc), sort_keys=False), encoding="utf-8")
    command("kubectl", "--context", CONTEXT, "create", "namespace", NS)
    command(*kube, "apply", "-f", str(manifest))
    name = dep["metadata"]["name"]
    command(*kube, "rollout", "status", "deployment/" + name, "--timeout=180s")
    command(*kube, "get", "deployment,pods,svc,endpointslice")
    observed = command(*kube, "exec", "deployment/" + name, "--", "sha256sum", uri,
                       capture_output=True, text=True).stdout.split()[0]
    require(observed == digest, "Empreinte différente dans le Pod.")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    pf = subprocess.Popen([*kube, "port-forward", "--address", "127.0.0.1",
                           "svc/" + svc["metadata"]["name"], f"{port}:80"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(35):
            try:
                health = http(base, "/health")
                if health.get("model_loaded") and health.get("model_uri") == uri:
                    break
            except OSError:
                pass
            time.sleep(1)
        else:
            raise RuntimeError("Service d'inférence non prêt.")
        fields = http(base, "/schema")["feature_names"]
        sample = load_wine(as_frame=True).data.iloc[0].to_dict()
        pred = http(base, "/predict", {"records": [{field: sample[field] for field in fields}]})
        require(pred["model_uri"] == uri and pred["count"] == 1 and pred["predictions"][0] in (0, 1, 2),
                "Prédiction invalide ou mauvais modèle.")
        proof = {**current, "run_id": run_id, "approved_by": reviewer, "dataset": DATASET,
                 "version": result["release"]["model_version"], "sha256": digest, "served_sha256": observed,
                 "deployment": name, "namespace": NS, "image": image, "prediction": pred["predictions"][0]}
        jsonfile(OUT / "prediction.json", proof)
        print(json.dumps(proof), flush=True)
    finally:
        pf.terminate()
        pf.wait(timeout=10)

if __name__ == "__main__":
    {"train": train, "deploy": deploy}[sys.argv[1]]()
