"""Tests de l'API de contrôle (aucun Silo, aucun Kubernetes : S3 simulé par moto, agents factices).

Lancer : python -m pytest tests/test_api.py -v
"""
import time

import boto3
import pytest
from fastapi.testclient import TestClient
from moto import mock_aws

import api.main as api_main
from core.contract import BUCKET_RAW, BUCKET_RUNS, AgentError, make_decision

CSV_SEMICOLON = "a;b;c;cible\n" + "\n".join(f"{i};{i * 2};{i % 3};{'oui' if i % 2 else 'non'}" for i in range(60))


def fake_agents(gate_decision="promote"):
    def make(name, update):
        def fn(state):
            return {**update, "decisions": [make_decision(name, "test", "ok", "faux agent")]}
        return fn

    return {
        "data": make("data", {"data": {"dataset_hash": "sha256:x", "task_type": "binary", "target": "cible"}}),
        "training": make("training", {"training": {"model_uri": "s3://b/k", "best": {"name": "m"}}}),
        "qa": make("qa", {"qa": {}}),
        "gate": make("gate", {"gate": {"decision": gate_decision, "reasons": [], "checks": {}}}),
        "release": make("release", {"release": {"model_version": "v1"}}),
    }


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr("core.storage.ENDPOINT", None)  # S3 simulé par moto (pas de Silo)
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        for bucket in (BUCKET_RAW, BUCKET_RUNS):
            s3.create_bucket(Bucket=bucket)
        api_main.AGENTS = fake_agents()
        yield TestClient(api_main.app)
    api_main.AGENTS = None


def upload(client, name="demo", csv=CSV_SEMICOLON, target="cible", **extra):
    return client.post("/api/datasets", data={"name": name, "target": target, **extra},
                       files={"file": ("data.csv", csv.encode("utf-8"), "text/csv")})


def wait_for(client, run_id, wanted, timeout=15):
    deadline = time.time() + timeout
    status = None
    while time.time() < deadline:
        status = client.get(f"/api/runs/{run_id}").json()["state"]["status"]
        if status in wanted:
            return status
        time.sleep(0.1)
    raise AssertionError(f"statut attendu {wanted}, dernier statut vu : {status}")


# --- datasets --------------------------------------------------------------
def test_preview_sans_cible_propose_la_derniere_colonne(client):
    r = client.post("/api/datasets/preview", files={"file": ("d.csv", CSV_SEMICOLON.encode(), "text/csv")})
    assert r.status_code == 200
    body = r.json()
    assert body["columns"] == ["a", "b", "c", "cible"]
    assert body["proposed_target"] == "cible" and body["target_is_proposal"] is True
    assert body["detected_task"] == "binary"
    assert body["delimiter"] == ";"
    assert any("À confirmer" in w for w in body["warnings"])


def test_preview_cible_inexistante(client):
    r = client.post("/api/datasets/preview", data={"target": "nope"},
                    files={"file": ("d.csv", CSV_SEMICOLON.encode(), "text/csv")})
    assert r.status_code == 400 and "absente" in r.json()["detail"]


def test_preview_fichier_vide_et_une_seule_colonne(client):
    assert client.post("/api/datasets/preview", files={"file": ("d.csv", b"  ", "text/csv")}).status_code == 400
    r = client.post("/api/datasets/preview", files={"file": ("d.csv", b"x\n1\n2\n3\n", "text/csv")})
    assert r.status_code == 400 and "Une seule colonne" in r.json()["detail"]


def test_upload_versionne_et_ecrit_le_yaml(client):
    r1 = upload(client, sensitive_features="a")
    assert r1.status_code == 201 and r1.json()["version"] == 1
    assert upload(client).json()["version"] == 2
    assert upload(client, name="autre").json()["version"] == 1
    assert client.get("/api/datasets").json() == [
        {"name": "autre", "versions": [1]}, {"name": "demo", "versions": [1, 2]}]
    from core.storage import read_text
    yaml_text = read_text(BUCKET_RAW, "demo/v1/dataset.yaml")
    assert "target: cible" in yaml_text and "- a" in yaml_text


@pytest.mark.parametrize("kwargs, fragment", [
    ({"name": "Mauvais Nom!"}, "Nom invalide"),
    ({"target": "inconnue"}, "absente"),
    ({"task": "magie"}, "Type de tâche inconnu"),
    ({"sensitive_features": "zzz"}, "sensible"),
])
def test_upload_refuse_les_entrees_invalides(client, kwargs, fragment):
    r = upload(client, **kwargs)
    assert r.status_code == 400 and fragment in r.json()["detail"]


# --- exécutions ------------------------------------------------------------
def test_parcours_complet_approbation(client):
    upload(client)
    r = client.post("/api/runs", json={"dataset": "demo", "version": 1})
    assert r.status_code == 202
    run_id = r.json()["run_id"]
    assert wait_for(client, run_id, {"WAITING_APPROVAL"}) == "WAITING_APPROVAL"

    # tant qu'un humain n'a pas décidé, rien n'est en production
    body = client.get(f"/api/runs/{run_id}").json()
    assert body["approval"] is None and "release" not in body["state"]

    d = client.post(f"/api/runs/{run_id}/decision",
                    json={"status": "approved", "by": "Josue", "comment": "ok"})
    assert d.status_code == 202
    assert wait_for(client, run_id, {"SUCCEEDED", "FAILED"}) == "SUCCEEDED"
    final = client.get(f"/api/runs/{run_id}").json()
    assert final["approval"]["by"] == "Josue" and final["state"]["release"]["model_version"] == "v1"

    summary = client.get("/api/runs").json()[0]
    assert summary["run_id"] == run_id and summary["gate_decision"] == "promote"


def test_refus_humain(client):
    upload(client)
    run_id = client.post("/api/runs", json={"dataset": "demo"}).json()["run_id"]
    wait_for(client, run_id, {"WAITING_APPROVAL"})
    client.post(f"/api/runs/{run_id}/decision", json={"status": "rejected", "by": "Josue", "comment": "non"})
    assert wait_for(client, run_id, {"REJECTED", "FAILED"}) == "REJECTED"


def test_gate_reject_ne_demande_pas_d_approbation(client):
    api_main.AGENTS = fake_agents("reject")
    upload(client)
    run_id = client.post("/api/runs", json={"dataset": "demo"}).json()["run_id"]
    assert wait_for(client, run_id, {"REJECTED", "WAITING_APPROVAL"}) == "REJECTED"
    r = client.post(f"/api/runs/{run_id}/decision", json={"status": "approved", "by": "x"})
    assert r.status_code == 409


def test_echec_d_un_agent_donne_failed_avec_message(client):
    agents = fake_agents()

    def boom(state):
        raise AgentError("données illisibles")

    agents["training"] = boom
    api_main.AGENTS = agents
    upload(client)
    run_id = client.post("/api/runs", json={"dataset": "demo"}).json()["run_id"]
    assert wait_for(client, run_id, {"FAILED"}) == "FAILED"
    assert "données illisibles" in client.get(f"/api/runs/{run_id}").json()["state"]["error"]


def test_une_seule_execution_a_la_fois(client):
    upload(client)
    assert api_main._RUN_LOCK.acquire(blocking=False)
    try:
        assert client.post("/api/runs", json={"dataset": "demo"}).status_code == 409
    finally:
        api_main._RUN_LOCK.release()


def test_run_dataset_inconnu_et_identifiants_invalides(client):
    assert client.post("/api/runs", json={"dataset": "fantome"}).status_code == 404
    assert client.post("/api/runs", json={"dataset": "../etc"}).status_code == 400
    assert client.get("/api/runs/pas-un-id").status_code == 400
    assert client.get("/api/runs/20260101-000000-abcd").status_code == 404
    assert client.post("/api/runs/20260101-000000-abcd/decision",
                       json={"status": "approved", "by": "x"}).status_code == 404


def test_decision_sans_nom_refusee(client):
    upload(client)
    run_id = client.post("/api/runs", json={"dataset": "demo"}).json()["run_id"]
    wait_for(client, run_id, {"WAITING_APPROVAL"})
    r = client.post(f"/api/runs/{run_id}/decision", json={"status": "approved", "by": "  "})
    assert r.status_code == 400 and "nom" in r.json()["detail"]
    assert api_main._RUN_LOCK.locked() is False  # le verrou n'est pas resté pris


# --- relais vers l'API du modèle ------------------------------------------
def test_relais_modele_injoignable_donne_503(client, monkeypatch):
    monkeypatch.setattr(api_main, "SERVING_URL", "http://127.0.0.1:9")  # port fermé
    r = client.get("/api/model/health")
    assert r.status_code == 503 and "port-forward" in r.json()["detail"]