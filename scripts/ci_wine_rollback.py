"""Test Kubernetes isolé : Wine v1 -> v2 -> v1, sans promotion ni production."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ci-rollback"
CLUSTER = "equipe-rollback-wine"
NAMESPACE = "wine-rollback"
KUBE = ("kubectl", "--context", f"kind-{CLUSTER}", "-n", NAMESPACE)


def run(*args, **kwargs):
    return subprocess.run(args, check=True, timeout=300, **kwargs)


def capture(*args):
    return run(*args, capture_output=True, text=True).stdout.strip()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def fixtures():
    import joblib
    from sklearn.datasets import load_wine
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    x, y = load_wine(return_X_y=True, as_frame=True)
    models = {
        "v1": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "v2": DecisionTreeClassifier(max_depth=1, random_state=42),
    }
    meta = {"task_type": "multiclass", "target": "target"}
    schema = {**meta, "features": [{"name": str(col)} for col in x.columns]}
    base = Path("/bundle")
    bundle = {}
    predictions = {}
    for version, model in models.items():
        model.fit(x, y)
        predictions[version] = model.predict(x)
        folder = base / version
        folder.mkdir(parents=True, exist_ok=True)
        artifact = folder / "model.joblib"
        joblib.dump(model, artifact)
        dump(folder / "schema.json", schema)
        dump(folder / "metadata.json", meta)
        bundle[version] = {
            "uri": str(artifact),
            "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        }
    row = next(i for i, (a, b) in enumerate(zip(predictions["v1"], predictions["v2"])) if a != b)
    for version in bundle:
        bundle[version]["expected_prediction"] = int(predictions[version][row])
    dump(base / "fixtures.json", {"versions": bundle, "sample": x.iloc[row].to_dict()})


def build(image):
    with tempfile.TemporaryDirectory(prefix="wine-rollback-") as temp:
        stage = Path(temp)
        for directory in ("core", "serving"):
            shutil.copytree(ROOT / directory, stage / directory, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(ROOT / "requirements-agents.txt", stage / "requirements-agents.txt")
        shutil.copyfile(Path(__file__), stage / "fixtures.py")
        dockerfile = (ROOT / "serving" / "Dockerfile").read_text(encoding="utf-8-sig")
        dockerfile = dockerfile.replace("FROM python:3.11-slim", "FROM python:3.12-slim")
        dockerfile += "\nCOPY fixtures.py /app/fixtures.py\nRUN python /app/fixtures.py fixtures\n"
        (stage / "Dockerfile").write_text(dockerfile, encoding="utf-8")
        run("docker", "build", "-t", image, str(stage))
    data = json.loads(capture("docker", "run", "--rm", "--entrypoint", "cat", image, "/bundle/fixtures.json"))
    require(data["versions"]["v1"]["sha256"] != data["versions"]["v2"]["sha256"], "Artefacts identiques.")
    run("kind", "load", "docker-image", image, "--name", CLUSTER)
    return data


def request(base, path, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=4) as response:
        return json.load(response)


def check(phase, expected, sample, deployment, service):
    resource = f"deployment/{deployment}"
    run(*KUBE, "rollout", "status", resource, "--timeout=150s")
    objects = capture(*KUBE, "get", "deployment,pods,service,endpointslice", "-o", "json")
    (OUT / f"{phase}-objects.json").write_text(objects + "\n", encoding="utf-8")
    observed = capture(*KUBE, "exec", resource, "--", "sha256sum", expected["uri"]).split()[0]
    require(observed == expected["sha256"], f"{phase}: mauvais artefact dans le pod.")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    with (OUT / f"{phase}-port-forward.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [*KUBE, "port-forward", "--address", "127.0.0.1", f"service/{service}", f"{port}:80"],
            stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(40):
                require(proc.poll() is None, f"{phase}: port-forward arrêté.")
                try:
                    health = request(base, "/health")
                    if health.get("model_loaded") and health.get("model_uri") == expected["uri"]:
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise RuntimeError(f"{phase}: modèle attendu non joignable via le Service.")
            pred = request(base, "/predict", {"records": [sample]})
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=10)
    require(pred.get("model_uri") == expected["uri"] and pred.get("count") == 1
            and pred.get("predictions") == [expected["expected_prediction"]],
            f"{phase}: la prédiction ou la version servie n'est pas celle attendue.")
    record = {"phase": phase, "sha256_expected": expected["sha256"], "sha256_in_pod": observed,
              "model_uri_served": pred["model_uri"], "prediction": pred["predictions"][0]}
    dump(OUT / f"{phase}.json", record)
    print(json.dumps(record), flush=True)
    return record


def main():
    import yaml

    require(os.getenv("GITHUB_ACTIONS") == "true" and os.getenv("GITHUB_REF_NAME") == "test/equipe-rollback-wine"
            and os.getenv("GITHUB_REPOSITORY") == "Honneyhema/Pipeline-MLOps-multi-agents-equipe",
            "Cette démonstration ne s'exécute que dans la branche de test dédiée.")
    OUT.mkdir(exist_ok=True)
    image = f"mlops-wine-rollback:run-{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    fixtures_data = build(image)
    v1 = fixtures_data["versions"]["v1"]
    v2 = fixtures_data["versions"]["v2"]
    dep, svc = yaml.safe_load_all((ROOT / "k8s" / "deployment.yaml").read_text(encoding="utf-8-sig"))
    dep["spec"]["revisionHistoryLimit"] = 2
    spec = dep["spec"]["template"]["spec"]
    spec["automountServiceAccountToken"] = False
    spec["containers"][0].update(image=image, imagePullPolicy="Never",
                                 env=[{"name": "MODEL_URI", "value": v1["uri"]}])
    for obj in (dep, svc):
        obj["metadata"]["namespace"] = NAMESPACE
    manifest = OUT / "initial-manifest.yaml"
    manifest.write_text(yaml.safe_dump_all([dep, svc], sort_keys=False), encoding="utf-8")
    deployment, service = dep["metadata"]["name"], svc["metadata"]["name"]
    sample = fixtures_data["sample"]
    run(*KUBE, "create", "namespace", NAMESPACE)
    run(*KUBE, "apply", "-f", str(manifest))
    first = check("01-v1", v1, sample, deployment, service)
    run(*KUBE, "set", "env", f"deployment/{deployment}", f"MODEL_URI={v2['uri']}")
    second = check("02-v2", v2, sample, deployment, service)
    run(*KUBE, "rollout", "undo", f"deployment/{deployment}")
    restored = check("03-rollback-v1", v1, sample, deployment, service)
    require(first["sha256_in_pod"] == restored["sha256_in_pod"] != second["sha256_in_pod"],
            "Le rollback n'a pas restauré exactement v1.")
    dump(OUT / "rollback.json", {"status": "passed", "commit": os.environ["GITHUB_SHA"],
                                 "cluster": CLUSTER, "service": service, "phases": [first, second, restored]})
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            print("Rollback vérifié sur kind : Wine v1 → v2 → v1.", file=summary)
            for phase in (first, second, restored):
                print(f"- {phase['phase']} : /predict = {phase['prediction']}, SHA-256 `{phase['sha256_in_pod']}`", file=summary)


if __name__ == "__main__":
    (fixtures if sys.argv[1:] == ["fixtures"] else main)()
