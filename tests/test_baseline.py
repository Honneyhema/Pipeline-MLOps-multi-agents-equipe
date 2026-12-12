"""Tests de la baseline non agentique (sans Silo : on lui passe des tableaux)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_diabetes, load_wine

from baseline.compare import build_table, summarize_agentic
from baseline.run_pipeline import run_on_dataframe
from core.contract import AgentError


def test_baseline_classification_multiclasse():
    df = load_wine(as_frame=True).frame
    r = run_on_dataframe(df, "target")
    assert r["task_type"] == "multiclass"
    assert r["algorithm"] == "logistic_regression"
    assert r["primary_metric"] == "f1_macro"
    assert r["primary_value"] > 0.9
    assert r["checks_performed"] == 0  # aucun contrôle qualité


def test_baseline_regression():
    df = load_diabetes(as_frame=True).frame
    r = run_on_dataframe(df, "target")
    assert r["task_type"] == "regression"
    assert r["algorithm"] == "ridge"
    assert r["primary_metric"] == "rmse"


def test_baseline_memes_donnees_de_test_que_le_pipeline():
    """Même découpage : les lignes de test ne dépendent que de la graine."""
    df = load_wine(as_frame=True).frame
    a = run_on_dataframe(df, "target")
    b = run_on_dataframe(df, "target")
    assert a["metrics"] == b["metrics"]
    assert a["n_rows_test"] == b["n_rows_test"]


def test_baseline_retire_la_classe_a_un_exemple():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=200), "y": rng.normal(size=200)})
    df["cible"] = np.where(df["x"] > 0, "oui", "non")
    df.loc[0, "cible"] = "rare"
    r = run_on_dataframe(df, "cible")
    assert any("un seul exemple" in w for w in r["warnings"])
    assert r["task_type"] == "binary"


def test_baseline_cible_absente():
    df = pd.DataFrame({"a": range(30), "b": range(30)})
    with pytest.raises(AgentError):
        run_on_dataframe(df, "inexistante")


def test_baseline_ne_rejette_jamais_une_cible_aleatoire():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(300, 5)), columns=list("abcde"))
    df["cible"] = rng.choice(["a", "b"], 300)
    r = run_on_dataframe(df, "cible")
    assert r["decision"].startswith("aucune")


def test_baseline_sauvegarde_le_modele(tmp_path):
    df = load_wine(as_frame=True).frame
    r = run_on_dataframe(df, "target", save_dir=tmp_path / "m")
    assert (tmp_path / "m" / "model.joblib").exists()
    assert r["artifact_path"].endswith("model.joblib")


def _fake_state():
    return {
        "run_id": "20261210-191107-bdd8",
        "status": "SUCCEEDED",
        "data": {"task_type": "multiclass"},
        "training": {"best": {"name": "logistic_regression"}},
        "qa": {"primary_metric": "f1_macro", "metrics": {"f1_macro": 0.97}, "dummy_metrics": {"f1_macro": 0.19}},
        "gate": {"decision": "promote", "reasons": ["OK : a", "OK : b", "ÉCHEC : c"]},
        "decisions": [
            {"ts": "2026-12-10T19:11:07+00:00", "agent": "data"},
            {"ts": "2026-12-10T19:11:37+00:00", "agent": "gate"},
            {"ts": "2026-12-10T19:50:00+00:00", "agent": "release"},  # après attente humaine : ignoré
        ],
    }


def test_resume_agentique():
    s = summarize_agentic(_fake_state())
    assert s["primary_value"] == 0.97
    assert s["checks_performed"] == 3
    assert s["checks_failed"] == 1
    assert s["seconds"] == 30.0
    assert s["model"] == "logistic_regression"


def test_resume_agentique_tolere_un_etat_vide():
    s = summarize_agentic({})
    assert s["primary_value"] is None and s["seconds"] is None


def test_tableau_de_comparaison():
    df = load_wine(as_frame=True).frame
    base = {"dataset": "wine", **run_on_dataframe(df, "target")}
    table = build_table([
        {"dataset": "wine", "baseline": base, "agentic": summarize_agentic(_fake_state())},
        {"dataset": "iris", "baseline": base, "agentic": None},
    ])
    assert "| wine |" in table and "| iris |" in table
    assert table.count("\n") == 3  # en-tête, séparateur, 2 lignes