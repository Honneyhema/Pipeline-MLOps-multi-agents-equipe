"""Compare le pipeline agentique (runs enregistrés dans Silo) à la baseline non agentique.

Pour chaque dataset : lance la baseline (mêmes données, même jeu de test), lit le DERNIER run
agentique terminé dans pipeline-runs/ et écrit un tableau Markdown dans docs/COMPARISON.md.

Usage :
    python -m baseline.compare                      # wine, diabetes, adult
    python -m baseline.compare wine iris diabetes
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

from baseline.run_pipeline import run as run_baseline

DEFAULT_DATASETS = ["wine", "diabetes", "adult"]
OUTPUT = Path("docs") / "COMPARISON.md"


def _parse_ts(value: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(value) if value else None
    except ValueError:
        return None


def summarize_agentic(state: dict) -> dict:
    """Extrait d'un state.json ce qui sert à la comparaison (tolère les champs absents)."""
    qa = state.get("qa") or {}
    gate = state.get("gate") or {}
    reasons = gate.get("reasons") or []
    primary = qa.get("primary_metric")
    # Durée de calcul automatique : du premier agent jusqu'au gate (hors attente humaine).
    stamps = [
        _parse_ts(d.get("ts"))
        for d in state.get("decisions") or []
        if d.get("agent") in ("data", "training", "qa", "gate")
    ]
    stamps = [t for t in stamps if t]
    seconds = (max(stamps) - min(stamps)).total_seconds() if len(stamps) >= 2 else None
    return {
        "run_id": state.get("run_id"),
        "task_type": (state.get("data") or {}).get("task_type"),
        "primary_metric": primary,
        "primary_value": (qa.get("metrics") or {}).get(primary) if primary else None,
        "dummy_value": (qa.get("dummy_metrics") or {}).get(primary) if primary else None,
        "model": ((state.get("training") or {}).get("best") or {}).get("name"),
        "gate_decision": gate.get("decision"),
        "checks_performed": len(reasons),
        "checks_failed": sum(1 for r in reasons if not str(r).startswith("OK")),
        "seconds": seconds,
        "status": state.get("status"),
    }


def latest_agentic(store, dataset: str) -> dict | None:
    for run_id in sorted(store.list_runs(), reverse=True):
        try:
            state = store.load(run_id)
        except Exception:  # noqa: BLE001 - un état illisible ne bloque pas la comparaison
            continue
        if state.get("dataset_name") == dataset and (state.get("qa") or {}).get("metrics"):
            return summarize_agentic(state)
    return None


def _num(v: float | None, digits: int = 4) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def build_table(rows: list[dict]) -> str:
    lines = [
        "| Dataset | Tâche | Métrique | Baseline | Agentique | Modèle baseline | Modèle agentique "
        "| Décision | Contrôles (échoués) | Temps baseline (s) | Temps agentique (s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        b, a = r["baseline"], r["agentic"]
        if a is None:
            agentic = ["—"] * 6
        else:
            agentic = [
                _num(a["primary_value"]),
                a["model"] or "—",
                a["gate_decision"] or "—",
                f"{a['checks_performed']} ({a['checks_failed']})",
                _num(a["seconds"], 1),
            ]
        lines.append(
            f"| {r['dataset']} | {b['task_type']} | {b['primary_metric']} | {_num(b['primary_value'])} "
            f"| {agentic[0]} | {b['algorithm']} | {agentic[1] if a else '—'} "
            f"| baseline : {b['decision']} ; agentique : {agentic[2] if a else '—'} "
            f"| 0 contre {agentic[3] if a else '—'} | {_num(b['total_seconds'], 1)} "
            f"| {agentic[4] if a else '—'} |"
        )
    return "\n".join(lines)


def main() -> None:
    from core.runstore import MinioStore  # import ici : le module reste utilisable sans Silo

    datasets = sys.argv[1:] or DEFAULT_DATASETS
    store = MinioStore()
    rows = []
    for name in datasets:
        print(f"→ {name} : baseline…", flush=True)
        baseline = run_baseline(name)
        agentic = latest_agentic(store, name)
        if agentic is None:
            print(f"  (aucun run agentique terminé pour {name} : lance-le d'abord)")
        rows.append({"dataset": name, "baseline": baseline, "agentic": agentic})

    table = build_table(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        "# Comparaison agentique et baseline\n\n"
        "Même nettoyage, même jeu de test. La baseline utilise un seul modèle linéaire fixe, "
        "sans validation croisée, sans contrôle qualité, sans gate et sans approbation. "
        "« Temps agentique » = calcul automatique (données, entraînement, QA, gate), hors attente humaine.\n\n"
        + table + "\n",
        encoding="utf-8",
    )
    print("\n" + table + f"\n\nÉcrit dans {OUTPUT}")


if __name__ == "__main__":
    main()