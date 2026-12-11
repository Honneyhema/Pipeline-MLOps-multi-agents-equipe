"""Génère des CSV « pièges » pour tester la robustesse du pipeline.

Usage :  python -m scripts.make_surprise_csvs [dossier_de_sortie]
Par défaut, les fichiers sont créés dans <dossier temporaire>/surprise_csv.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)


def base_clients(n: int) -> pd.DataFrame:
    age = rng.integers(18, 70, n)
    revenu = (age * 400 + rng.normal(0, 3000, n)).round(0)
    ville = rng.choice(["Genève", "Zürich", "Montréal", "Besançon"], n)
    achete = np.where(revenu + rng.normal(0, 4000, n) > 17000, "oui", "non")
    return pd.DataFrame({"age": age, "ville": ville, "revenu": revenu, "achete": achete})


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.gettempdir()) / "surprise_csv"
    out.mkdir(parents=True, exist_ok=True)

    # 1. Encodage latin-1, séparateur « ; », accents, cible texte oui/non
    base_clients(300).to_csv(out / "01_latin1_accents.csv", sep=";", index=False, encoding="latin-1")

    # 2. Doublons : 150 lignes distinctes, chacune répétée 3 fois
    d = base_clients(150)
    pd.concat([d, d, d]).sample(frac=1, random_state=1).to_csv(out / "02_doublons.csv", index=False)

    # 3. Une classe n'a qu'UN exemple (le découpage stratifié est impossible)
    d = base_clients(200)
    d["achete"] = np.where(np.arange(200) == 0, "peut-etre", d["achete"])
    d.to_csv(out / "03_classe_a_1_exemple.csv", index=False)

    # 4. Très petit dataset (30 lignes)
    base_clients(30).to_csv(out / "04_tres_petit_30_lignes.csv", index=False)

    # 5. Dates et texte libre
    d = base_clients(300)
    d.insert(0, "date_inscription", pd.date_range("2023-01-01", periods=300, freq="D").astype(str))
    d.insert(1, "commentaire", [f"Client satisfait numéro {i} très long commentaire libre" for i in range(300)])
    d.to_csv(out / "05_dates_et_texte_libre.csv", index=False)

    # 6. Cible aléatoire : aucun modèle ne peut faire mieux que le hasard
    d = pd.DataFrame(rng.normal(size=(300, 5)), columns=[f"x{i}" for i in range(5)])
    d["cible"] = rng.choice(["a", "b"], 300)
    d.to_csv(out / "06_cible_aleatoire.csv", index=False)

    # 7. Une seule colonne (doit être refusé avec un message clair)
    pd.DataFrame({"seule": range(100)}).to_csv(out / "07_une_seule_colonne.csv", index=False)

    # 8. Valeurs manquantes partout + colonne identifiant texte
    d = base_clients(300)
    d.insert(0, "client_ref", [f"CUST-{i:04d}" for i in range(300)])
    for col in ("age", "revenu", "ville"):
        d.loc[rng.choice(300, 60, replace=False), col] = np.nan
    d.to_csv(out / "08_manquants_et_id_texte.csv", index=False)

    print(f"{len(list(out.glob('*.csv')))} fichiers créés dans : {out}")


if __name__ == "__main__":
    main()