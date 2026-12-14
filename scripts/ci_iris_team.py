"""Vrai test d'intégration du pipeline sur un CSV public."""
import hashlib
import json
import os
from pathlib import Path

import yaml
from sklearn.datasets import load_iris

from core.contract import BUCKET_RAW, raw_key
from core.storage import get_s3, read_bytes, write_bytes, write_text
from core.registry import parse_uri
from orchestrator.graph import start_run, summarize

def main():
    name = "iris-actions"
    frame = load_iris(as_frame=True).frame.rename(columns={"target": "species"})
    csv = frame.to_csv(index=False).encode()
    cfg = {"name": name, "target": "species", "task": "multiclass"}
    client = get_s3()
    present = {row["Name"] for row in client.list_buckets()["Buckets"]}
    for bucket in ("raw-data", "clean-data", "model-registry", "pipeline-runs", "mlflow"):
        if bucket not in present:
            client.create_bucket(Bucket=bucket)
    write_bytes(BUCKET_RAW, raw_key(name, 1), csv)
    write_text(BUCKET_RAW, raw_key(name, 1, "dataset.yaml"), yaml.safe_dump(cfg))
    state = start_run(name, config=cfg, notifier=lambda *a, **k: None)
    print(summarize(state), flush=True)
    result = {
        "commit": os.environ.get("GITHUB_SHA"), "dataset": name, "rows": len(frame),
        "run_id": state["run_id"], "status": state["status"],
        "model": (state.get("training") or {}).get("best"), "gate": state.get("gate"),
        "metrics": (state.get("qa") or {}).get("metrics"),
        "baseline": (state.get("qa") or {}).get("dummy_metrics"),
    }
    out = Path(".ci-proof")
    out.mkdir(exist_ok=True)
    (out / "iris-ci.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if state["status"] != "WAITING_APPROVAL" or (state.get("gate") or {}).get("decision") != "promote" or state.get("release"):
        raise SystemExit("Le pipeline doit passer le gate et s'arreter avant toute livraison.")
    bucket, key = parse_uri(state["training"]["model_uri"])
    result["candidate_sha256"] = hashlib.sha256(read_bytes(bucket, key)).hexdigest()
    (out / "iris-ci.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

if __name__ == "__main__":
    main()
