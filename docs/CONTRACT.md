# Contrat d'interfaces : pipeline MLOps multi-agents

Ce document et `core/contract.py` sont la référence commune des blocs du projet. Toute modification passe par une Pull Request dont le titre commence par `contrat:` ; le document et le code du contrat y sont modifiés ensemble, puis les tests et les agents concernés sont mis à jour.

Le contrat a été écrit pour trois personnes et reste la référence commune du projet : chaque bloc est porté par un membre de l'équipe (voir section 2), et toute modification du contrat passe par une Pull Request relue par les deux autres.

## 1. Périmètre

Le pipeline traite **un dataset tabulaire (CSV) d'apprentissage supervisé** : classification binaire, classification multiclasse ou régression. Hors périmètre : images, texte, audio, séries temporelles, apprentissage non supervisé.

L'utilisateur dépose le CSV depuis l'interface (ou par script) avec un fichier `dataset.yaml` ; le pipeline détecte le type de tâche, propose des algorithmes, entraîne, contrôle, puis déploie après approbation humaine. « N'importe quel dataset » signifie n'importe quel CSV de ce type, y compris imparfait (séparateur `;`, encodage latin-1, valeurs manquantes, doublons, colonne identifiant).

## 2. Blocs et fichiers

| Bloc | Rôle | Fichiers |
|---|---|---|
| Données et modèle | Agent Data, Agent Training | `agents/data_agent.py`, `agents/training_agent.py`, `core/profiling.py`, `core/modeling.py`, `core/ingest.py`, `core/canonical.py` |
| Contrôle | Orchestrateur, Agent QA, quality gate, baseline | `orchestrator/graph.py`, `agents/qa_agent.py`, `core/qa.py`, `core/gate.py`, `config/quality_gate.yaml`, `baseline/` |
| Livraison | Agent Release, serving, Kubernetes, CI, API de contrôle, interface | `agents/release_agent.py`, `serving/`, `k8s/`, `.github/workflows/`, `api/`, `frontend/` |
| Partagé | Contrat, stockage, découpage, état des exécutions | `core/contract.py`, `core/storage.py`, `core/split.py`, `core/runstore.py`, `core/registry.py`, `core/approval.py`, `core/notify.py` |

Répartition : les blocs sont ceux du contrat (Ahmat : contrat, stockage, orchestrateur, QA et quality gate ; Hereta : Agents Data et Training, profilage, modélisation, module LLM ; Clément : Agent Release, API de prédiction, manifestes Kubernetes, API de contrôle, interface React, baseline, CI et scripts de robustesse). `git log` donne l'auteur de chaque commit. Le module `core/llm.py` prévu par le contrat existe : il est implémenté et testé avec un faux client, mais aucun fournisseur de LLM n'est branché par défaut (voir section 7).

## 3. Organisation du stockage (Silo, compatible S3)

```
raw-data/<dataset>/v<N>/data.csv                        # dépôt de l'utilisateur, tel que reçu
raw-data/<dataset>/v<N>/dataset.yaml
clean-data/<dataset>/v<N>/clean.csv                     # sortie de l'Agent Data
clean-data/<dataset>/v<N>/profile.json
model-registry/<dataset>/candidates/<run_id>/model.joblib   # modèle entraîné, avant approbation
model-registry/<dataset>/candidates/<run_id>/qa_report.json
model-registry/<dataset>/v<N>/model.joblib              # modèle promu (Pipeline complet)
model-registry/<dataset>/v<N>/schema.json
model-registry/<dataset>/v<N>/metadata.json
model-registry/<dataset>/production.json                # version en production (+ la précédente)
pipeline-runs/<run_id>/state.json                       # état, réécrit après chaque étape
pipeline-runs/<run_id>/approval.json                    # décision humaine
mlflow/                                                 # artefacts MLflow
```

Les cinq buckets (`raw-data`, `clean-data`, `model-registry`, `pipeline-runs`, `mlflow`) sont créés une fois : `docker exec silo mcli mb local/raw-data local/clean-data local/mlflow local/model-registry local/pipeline-runs`.

`write_bytes` de `core/storage.py` passe par `upload_file` et un fichier temporaire : c'est la seule méthode fiable avec Silo sous Docker Desktop (voir `docs/REPORT_NOTES.md`). Ne pas la simplifier.

## 4. `dataset.yaml`

```yaml
name: adult
target: class
task: auto                       # auto | binary | multiclass | regression
sensitive_features: [sex, race]  # optionnel : active la mesure d'équité
```

Sans ce fichier, l'Agent Data propose la dernière colonne comme cible et le signale dans `warnings`. L'interface fait **confirmer la cible par l'humain** avant tout dépôt : l'API de contrôle exige donc toujours une cible et écrit elle-même le `dataset.yaml`.

## 5. État partagé et traçabilité

Défini dans `core/contract.py` (`PipelineState`). Règles :
- un agent **lit** tout l'état mais **n'écrit que sa section** (`data`, `training`, `qa`, `gate`, `release`) et `decisions` ;
- chaque agent renvoie un dictionnaire partiel, par exemple `{"data": {...}, "decisions": [make_decision(...)]}` ;
- l'orchestrateur écrit l'état complet dans `pipeline-runs/<run_id>/state.json` **après chaque étape** ;
- la décision humaine est écrite dans un **fichier séparé** (`approval.json`) : l'orchestrateur est seul à écrire `state.json`, donc aucun conflit d'écriture ;
- tout échec lève `AgentError` : le pipeline s'arrête, `status = FAILED`, le message est explicite et une notification est émise.

Statuts : `RUNNING`, `WAITING_APPROVAL`, `SUCCEEDED`, `REJECTED`, `FAILED`.

Découpage train/test : **une seule fonction**, `core/split.py::split_data(df, target, task_type)`, avec `SEED = 42`, `TEST_SIZE = 0.2` et stratification pour la classification. Training, QA et baseline l'appellent, donc ils utilisent exactement le même jeu de test. Une classe à un seul exemple provoque une erreur explicite (pas de contournement silencieux) ; l'Agent Data retire ces classes en amont et le signale.

## 6. Signatures

### Agent Data

```python
# agents/data_agent.py
def run(state: PipelineState) -> dict: ...
#   lit  : state["dataset_name"], ["dataset_version"], ["config"]
#   écrit: state["data"] (DataSection) + decisions

# core/ingest.py
def read_dataset_csv(payload: bytes) -> tuple[DataFrame, dict]: ...
#   encodage et séparateur détectés automatiquement, virgules décimales corrigées ;
#   renvoie le tableau et {encoding, delimiter, warnings, ...}
def resolve_column(wanted: str, columns: list[str]) -> tuple[str | None, str | None]: ...
#   retrouve une colonne (casse, espaces) ou renvoie une suggestion

# core/profiling.py
def profile_dataframe(df, target: str) -> dict: ...
def detect_task(y, declared: str = "auto") -> tuple[TaskType, list[str]]: ...
#   cas ambigus signalés dans les avertissements, jamais tranchés en silence
def clean_dataframe(df, target: str, protected: Iterable[str] = (), max_duplicate_share=...) -> tuple[DataFrame, dict]: ...
#   NON-FUITE : doublons (seulement s'ils sont peu nombreux), colonnes constantes ou identifiant,
#   valeurs invalides. `protected` : colonnes jamais supprimées (colonnes sensibles).
#   L'imputation et l'encodage se font dans le Pipeline sklearn.
def compute_hash(df) -> str: ...        # sha256 du CSV canonique (core/canonical.py)
```

### Agent Training

```python
# agents/training_agent.py
def run(state: PipelineState) -> dict: ...
#   lit  : state["data"], state["agent_mode"] ; écrit: state["training"] + decisions

# core/modeling.py
ALLOWED_ESTIMATORS: dict[str, list[str]] = {
    "binary":     ["logistic_regression", "random_forest", "hist_gradient_boosting"],
    "multiclass": ["logistic_regression", "random_forest", "hist_gradient_boosting"],
    "regression": ["ridge", "random_forest", "hist_gradient_boosting"],
}
def propose_candidates(profile: dict, task_type: TaskType) -> list[Candidate]: ...
def validate_candidates(candidates, task_type) -> list[Candidate]: ...   # liste blanche
def build_pipeline(profile: dict, name: str, params: dict, task_type: str) -> Pipeline: ...
#   ColumnTransformer (imputation + encodage + échelle) + estimateur
def cross_validate_candidates(X, y, task_type, candidates, profile) -> tuple[list[CandidateResult], dict[str, str]]: ...
def select_best(results, task_type) -> CandidateResult: ...
def train_final(X_train, y_train, task_type, best: dict, profile: dict) -> Pipeline: ...
#   les paramètres, métriques, graine et versions de dépendances sont journalisés dans MLflow
```

### Agent QA

```python
# agents/qa_agent.py
def run(state: PipelineState) -> dict: ...
#   lit  : state["training"]["model_uri"], state["data"], state["config"]
#   écrit: state["qa"] (QASection) + decisions

# core/qa.py : métriques sur le jeu de test, modèle trivial (Dummy), robustesse au bruit
#   (bruit gaussien sur les variables numériques), dérive train/test, équité
```

Écart avec le contrat initial : la dérive est mesurée par des **tests statistiques maison** (Kolmogorov-Smirnov pour le numérique, khi-deux pour le catégoriel, via SciPy) et l'équité par des définitions **identiques à celles de Fairlearn** (vérifiées dans `tests/test_qa.py`), sans dépendre ni d'Evidently ni de Fairlearn. Cela réduit les dépendances de l'image et de la CI.

### Quality gate

```python
# core/gate.py
def evaluate_gate(qa: dict, cfg: dict, task_type: str) -> GateSection: ...
def run(state: PipelineState, config_path: str = DEFAULT_CONFIG) -> dict: ...   # nœud de l'orchestrateur
```

Cinq critères (`checks`) : `beats_dummy`, `no_regression_vs_production`, `robust_to_noise`, `no_drift`, `fairness`. Chaque critère produit une raison lisible, préfixée `OK :` ou `ÉCHEC :`.

### Agent Release

```python
# agents/release_agent.py
def run(state: PipelineState) -> dict: ...
#   PRÉCONDITIONS : gate = promote, approval.status == "approved", empreinte du dataset cohérente ; sinon AgentError
#   étapes : promotion dans model-registry (+ production.json, avec la version précédente)
#            -> build de l'image Docker -> déploiement Kubernetes -> test de fumée -> retour arrière si échec
#   écrit: state["release"] (ReleaseSection) + decisions
```

Seul cet agent a le droit de modifier le cluster. Chaque étape se désactive par variable d'environnement (`RELEASE_ENABLE_DOCKER`, `RELEASE_ENABLE_K8S`, `RELEASE_SMOKE_TEST`, toutes actives par défaut). Le test de fumée vérifie `/health`, `/schema`, une prédiction valide et le **refus (422)** d'une requête incomplète. En cas d'échec, `production.json` et le déploiement Kubernetes reviennent à la version précédente et une `AgentError` explicite est levée.

Le cluster ne porte qu'**une API de modèle** (`mlops-model-api`) : chaque release remplace le modèle précédemment servi.

### Orchestrateur

```
Phase A  (run)    : data -> training -> qa -> gate
                    gate = reject   -> fin, status = REJECTED
                    gate = promote  -> status = WAITING_APPROVAL (fin de la phase A)
Phase B  (resume) : lit approval.json
                    approved -> release -> SUCCEEDED ;  rejected -> REJECTED
AgentError ou erreur imprévue n'importe où -> status = FAILED, notification
```

Fonctions : `start_run(dataset, version, mode, store, agents, notifier, config, run_id)` et `resume_run(run_id, ...)`. `new_run_id()` fabrique l'identifiant ; il peut être imposé à `start_run` pour que l'API de contrôle le connaisse avant la fin du run.

## 7. Mode « règles » ou « LLM »

- Variable d'environnement `AGENT_MODE` = `rules` (défaut) ou `llm`. Le mode est enregistré dans l'état.
- `rules` : `propose_candidates` applique une table de décision (taille du dataset, déséquilibre, types de colonnes). Aucun accès réseau. **C'est le seul mode utilisé en pratique.**
- `llm` : le modèle reçoit un résumé numérique du profil (jamais de données brutes ni de texte du dataset) ; sa sortie est validée contre `ALLOWED_ESTIMATORS` et leurs bornes ; repli obligatoire sur `rules`. Implémenté dans `core/llm.py` et testé avec un faux client. Aucun fournisseur réel n'est branché : sans `LLM_PROVIDER` et `LLM_MODEL`, l'Agent Training retombe sur `rules`.
- Un LLM ne reçoit aucun outil capable de toucher au cluster ni au registre.

## 8. Quality gate (`config/quality_gate.yaml`)

Les seuils absolus n'ont pas de sens sur un dataset arbitraire : le gate est **relatif**. Valeurs actuelles :

```yaml
classification:                    # binary et multiclass ; métrique : f1_macro
  min_gain_over_dummy: 0.10
  max_regression_vs_production: 0.02
  max_metric_drop_under_noise: 0.05
  max_drifted_share: 0.30
  fairness:                        # appliqué seulement si sensitive_features est déclaré
    max_demographic_parity_difference: 0.20   # binaire
    max_equalized_odds_difference: 0.30       # binaire
    max_relative_metric_gap: 0.25             # multiclasse
regression:                        # métrique : rmse (plus petit = meilleur)
  min_gain_over_dummy: 0.10
  max_regression_vs_production: 0.05
  max_metric_drop_under_noise: 0.10
  max_drifted_share: 0.30
  fairness:
    max_relative_metric_gap: 0.25
human_approval:
  required: true
```

L'approbation humaine reste **toujours requise**, même si le gate est favorable. Les seuils sont des points de départ : sur les datasets de test, `adult` est rejeté (perte sous bruit 9,2 % pour un maximum de 5 % ; parité démographique 0,213 pour un maximum de 0,20) et `california_housing` aussi (bruit 37,3 % pour un maximum de 10 %). Ces rejets sont conservés : les assouplir uniquement pour faire passer ces modèles irait contre le principe d'un gate relatif.

## 9. Registre de modèles

`model.joblib` contient le **Pipeline complet** (préprocesseur + estimateur) : l'API de prédiction n'a besoin d'aucune logique propre à un dataset. `schema.json` liste les colonnes d'entrée (nom, type). `metadata.json` décrit le modèle (dataset, version et empreinte, tâche, cible, algorithme, métriques, commit Git, date, identifiants MLflow et d'exécution, décision du gate, personne qui a approuvé) ; sa liste exacte de champs est celle écrite par `agents/release_agent.py`.

`production.json` désigne la version en production et conserve la précédente (`previous`) pour le retour arrière.

## 10. API de prédiction (`serving/`)

Configurée par `MODEL_URI` (variable d'environnement). Le schéma d'entrée est lu dans le registre.

| Route | Rôle |
|---|---|
| `GET /health` | état du service : `status`, `model_loaded`, `model_uri`, `task_type` |
| `GET /schema` | `model_uri`, `target`, `task_type`, `features` (nom, type), `feature_names` |
| `POST /predict` | corps `{"records": [{...}]}` → `{"model_uri", "count", "predictions", "probabilities"}` ; **422** si des colonnes manquent, avec la liste des colonnes absentes |

## 11. API de contrôle (`api/main.py`) et interface (`frontend/`)

Le navigateur ne peut ni lire Silo ni lancer Python : l'interface React (Vite) parle à une API de contrôle FastAPI qui réutilise l'orchestrateur, le stockage et l'approbation. L'ancienne interface Streamlit est supprimée.

```
Navigateur (React, port 5173) --/api--> API de contrôle (FastAPI, port 8080) --> orchestrateur, Silo, MLflow
```

| Route | Rôle |
|---|---|
| `GET /api/health` | `{status, busy}` |
| `GET /api/datasets` | datasets et versions déposés |
| `POST /api/datasets/preview` | lit un CSV sans l'enregistrer : colonnes, cible proposée, tâche détectée, avertissements, aperçu |
| `POST /api/datasets` | dépose `data.csv` et `dataset.yaml` dans `raw-data/<nom>/v<N>/` (N = version suivante) |
| `POST /api/runs` | lance le pipeline en arrière-plan (202, `run_id`) |
| `GET /api/runs`, `GET /api/runs/{id}` | liste des exécutions ; état complet, approbation, `busy` |
| `POST /api/runs/{id}/decision` | `{status: approved\|rejected, by, comment}` : écrit l'approbation puis reprend le run (phase B) |
| `GET /api/model/health`, `/schema`, `POST /api/model/predict` | relais vers l'API de prédiction (`SERVING_URL`, défaut `http://localhost:8000`) |

Règles : une seule exécution à la fois (409), une décision n'est acceptée que si le run est en `WAITING_APPROVAL`, le nom de la personne qui décide est obligatoire. **Pas d'authentification** : usage local seulement (ne pas exposer l'API avec `--host 0.0.0.0`).

L'interface permet de : déposer un CSV et confirmer la cible, suivre les étapes (mise à jour toutes les 2 secondes), lire les raisons du gate, approuver ou refuser, interroger le modèle déployé.

## 12. CI/CD

Un runner GitHub hébergé **n'atteint pas** le `localhost` de la machine de développement. Décision retenue :

- **CI (`.github/workflows/pipeline.yml`)** : `pytest` complet **sans Silo, MLflow ni Kubernetes** (stockage en mémoire `MemoryStore` pour l'orchestrateur, faux S3 avec `moto` pour l'API), puis la baseline sur wine, puis lint et build de l'interface. Dépendances : `requirements-ci.txt`.
- **Phase A** (analyse) est testée en CI avec des agents factices et en local avec les vrais agents ; **phase B** (release : image Docker, Kubernetes) est déclenchée **à la main** depuis l'interface, après approbation humaine.

## 13. Baseline non agentique et comparaison

`baseline/run_pipeline.py` : les **mêmes fonctions de `core/`** (nettoyage, détection de tâche, découpage, préprocesseur) avec un **algorithme fixe** (régression logistique ou Ridge), sans validation croisée, sans orchestrateur, sans contrôle ni gate, sans approbation. `baseline/compare.py` écrit le tableau comparatif dans `docs/COMPARISON.md`, sur le même jeu de test et la même graine.

| Dataset | Métrique | Baseline | Agentique | Gate |
|---|---|---|---|---|
| wine | f1_macro | 0,9710 | 0,9710 | promote |
| diabetes | rmse | 53,7775 | 53,7775 | promote |
| adult | f1_macro | 0,7741 | 0,8100 | reject (bruit, équité) |

Lecture : sur wine et diabetes, le même modèle linéaire est retenu, donc aucun gain de précision ; sur adult, la sélection par validation croisée gagne 3,6 points de f1. L'apport des agents est surtout le **contrôle** : 5 vérifications automatiques contre 0, une approbation tracée, et un rejet là où la baseline déploierait. Les jeux de test sont petits (36 lignes pour wine) : de petits écarts ne sont pas significatifs.

## 14. Règles Git

- Une branche par fonctionnalité ; jamais de commit direct sur `main`.
- Une Pull Request par branche, même sans relecteur : elle montre l'historique et déclenche la CI. À la place de la relecture par deux autres membres, une **auto-relecture** (relire le diff ; tests ajoutés ; contrat respecté ; pas de secret) est consignée dans la description de la PR.
- Fusion par **commit de fusion** (pas de squash) pour conserver l'historique des auteurs, seulement si la CI est verte.
- Modifier le contrat : `docs/CONTRACT.md` et `core/contract.py` dans la même PR, titre préfixé `contrat:`.
- Identité Git configurée avant le premier commit ; aucun secret dans Git (`.env`, `mlflow.db`, `artifacts/` ignorés).

## 15. Limites connues et questions ouvertes

1. **Mode `llm`** : implémenté et testé avec un faux client, mais aucun fournisseur réel n'est branché (section 7).
2. **Un seul modèle en ligne**, une seule exécution à la fois.
3. **Colonnes « identifiant »** : une colonne numérique d'entiers tous distincts est retirée comme identifiant, même si elle est utile (un revenu en entiers par exemple). Elle apparaît dans « Colonnes retirées » avec une raison trompeuse.
4. **Doublons** : supprimés seulement s'ils sont peu nombreux ; au-delà ils sont conservés avec un avertissement et l'évaluation peut être optimiste.
5. **Équité** : les colonnes sensibles servent à la mesurer, pas à la corriger.
6. **Seuils du gate** : calibrés seulement sur les quatre datasets de test.
7. **Pas d'authentification** sur l'API de contrôle.