# Pipeline MLOps multi-agents

![CI](https://github.com/Honneyhema/Pipeline-MLOps-multi-agents-equipe/actions/workflows/pipeline.yml/badge.svg)

Un utilisateur dépose **un CSV tabulaire supervisé** (classification binaire, multiclasse ou régression). Le système profile les données, les nettoie, entraîne plusieurs modèles, les contrôle, **attend l'approbation d'un humain**, puis déploie le modèle sous forme d'API sur Kubernetes.

```
CSV ─▶ Data ─▶ Training ─▶ QA ─▶ Gate ─▶ approbation humaine ─▶ Release ─▶ API de prédiction
```

Projet de classe réalisé par une équipe de trois personnes (groupe 04). Voir « Équipe et contributions » plus bas.

**Historique** : l'équipe a d'abord travaillé en parallèle sur un prototype dans le dépôt d'Ahmat ([`ahmatissa08/Pipeline-MLOps-multi-agents`](https://github.com/ahmatissa08/Pipeline-MLOps-multi-agents), interface Studio et livraison sur branches de test). **Le dépôt livré est celui-ci** : chaque membre y a poussé sa partie sous son propre compte, par Pull Request relue par un autre membre.

## Principes

- **Quality gate déclaratif** (`config/quality_gate.yaml`) : les critères de performance sont relatifs (gain minimal sur un modèle trivial, perte maximale face au modèle en production, perte maximale sous bruit, part maximale de variables en dérive). En classification binaire, l'équité est jugée sur des seuils fixes de différence entre groupes.
- **Pas de fuite de données** : l'Agent Data ne fait que des opérations sans fuite ; imputation et encodage sont dans le Pipeline scikit-learn.
- **Un seul découpage train/test** (graine 42, 20 %), partagé par Training et QA.
- **Approbation humaine toujours requise**, même si le gate dit « promote ».
- **Seul l'Agent Release touche au cluster**, et seulement après approbation.
- **Un agent propose, des scripts exécutent** : en mode `llm`, les propositions du modèle de langage passent par une liste blanche d'algorithmes et de paramètres bornés, avec repli automatique sur les règles.

Le contrat complet est dans [`docs/CONTRACT.md`](docs/CONTRACT.md) et `core/contract.py`.

## Prérequis

- Docker Desktop avec **Kubernetes activé** (Settings → Kubernetes → Enable) pour l'étape de déploiement. Le contexte `kubectl` doit être `docker-desktop` (`kubectl config use-context docker-desktop`). L'Agent Release construit l'image avec le Docker local et suppose que le cluster la partage : **minikube et kind ne sont pas pris en charge** tels quels.
- Accès à Internet au premier lancement (le conteneur MLflow installe ses dépendances au démarrage)
- Python 3.12 (celui des Dockerfile et de la CI)
- Node.js 22 ou plus (interface React)

## Installation

macOS / Linux :

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-agents.txt -r requirements-orchestrator.txt -r requirements-api.txt
cd frontend && npm install && cd ..
```

Windows (PowerShell) :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-agents.txt -r requirements-orchestrator.txt -r requirements-api.txt
cd frontend; npm install; cd ..
```

N'installez pas d'autre fichier `requirements*.txt` en plus de ceux-ci : ils fixent des versions précises (pandas 3, scikit-learn 1.9).

## Démarrage

**1. Infrastructure** (Silo, compatible S3, et MLflow)

```bash
docker compose up -d
docker compose ps        # attendre que mlflow soit « healthy » (environ une minute)
docker exec silo mcli alias set local http://127.0.0.1:9000 minioadmin minioadmin
for b in raw-data clean-data mlflow model-registry pipeline-runs; do docker exec silo mcli mb --ignore-existing local/$b; done
python -m scripts.healthcheck
```

(Sous PowerShell, lancer les cinq `docker exec silo mcli mb --ignore-existing local/<nom>` l'un après l'autre.) La création des buckets ne se fait qu'une fois. Console Silo : http://localhost:9001 (`minioadmin` / `minioadmin`). MLflow : http://localhost:5000.

> **macOS** : si le port 5000 est déjà pris (`address already in use`), désactiver *Réglages Système → Général → AirDrop et Handoff → Récepteur AirPlay*.

**2. Datasets d'exemple** (adult, wine, diabetes, california_housing)

```bash
python -m scripts.seed_datasets
```

**3. Agents Data et Training** (étape facultative : l'orchestrateur de l'étape 4 les enchaîne)

```bash
python -m scripts.run_data_agent wine
python -m scripts.run_training_agent wine
```

L'Agent Data nettoie le jeu de données et enregistre un rapport ; l'Agent Training entraîne les candidats, les compare par validation croisée (5 plis) et suit les essais dans MLflow.

**4. Pipeline complet avec approbation humaine**

```bash
python -m orchestrator.graph run wine
python -m scripts.approve <run_id> approved --by "Nom" --comment "..."
python -m orchestrator.graph resume <run_id>
python -m orchestrator.graph status <run_id>
```

Remplacer `<run_id>` par l'identifiant affiché par la commande `run`. Le pipeline s'arrête en `WAITING_APPROVAL` tant qu'aucune décision humaine n'est enregistrée. Après `resume`, le statut attendu est `SUCCEEDED` (le build de l'image et le déploiement prennent quelques minutes).

**5. API de contrôle et interface**

```bash
python -m uvicorn api.main:app --port 8080     # documentation : http://localhost:8080/docs
cd frontend && npm run dev                      # interface : http://localhost:5173
```

**6. Tester le modèle déployé** (après une première release)

```bash
kubectl get pods                                  # mlops-model-api doit être Running (1/1)
kubectl port-forward svc/mlops-model-api 8000:80  # dans un terminal à part
curl http://localhost:8000/health
```

`/health` renvoie `model_loaded: true` et l'URI du modèle. `POST /predict` attend `{"records": [{"<colonne>": valeur, ...}]}` avec toutes les colonnes d'entrée du modèle (une requête avec une colonne manquante renvoie une erreur 422 qui liste les colonnes attendues).

## Mode LLM

```bash
AGENT_MODE=llm python -m scripts.run_training_agent wine
```

Le module `core/llm.py` envoie au modèle de langage un **résumé uniquement numérique** du jeu de données (sept valeurs : tâche, nombre de lignes, nombre de variables numériques et catégorielles, cardinalité maximale, taux maximal de valeurs manquantes, déséquilibre). Aucun nom de colonne ni libellé n'est transmis. La réponse doit être un JSON validé par la liste blanche de `core/modeling.py`.

Aucun fournisseur de LLM n'est branché par défaut : sans `LLM_PROVIDER` et `LLM_MODEL`, l'agent consigne une décision `[system] repli` et continue avec les règles. Le mode est testé avec un faux client (`tests/test_llm.py`), y compris la preuve qu'aucun texte du jeu de données n'atteint la requête.

## Livraison continue (GitHub Actions)

Deux chaînes distinctes :

- **Déploiement local** (étape 4 de « Démarrage ») : l'Agent Release construit l'image Docker, applique `k8s/deployment.yaml` sur le Kubernetes de Docker Desktop, lance un test de fumée et restaure la version précédente en cas d'échec.
- **Livraison par GitHub Actions** (`.github/workflows/wine-approbation-equipe.yml`, `scripts/ci_wine_team.py`), lancée à la main depuis l'onglet *Actions* (« Run workflow ») sur `main`. Elle n'a besoin d'aucune machine à nous :
  1. un premier job entraîne le jeu Wine sur un runner GitHub (Silo et MLflow démarrés avec `docker compose`), applique le quality gate et conserve le modèle candidat en artefact ;
  2. le second job est rattaché à l'environnement GitHub **`mlops-deployment`**, qui impose une **approbation humaine** par un relecteur désigné : sans validation, rien n'est déployé ;
  3. après approbation, il crée un cluster `kind` éphémère, déploie le modèle, appelle `/health` et `/predict`, dépose les preuves en artefact puis détruit le cluster. [Run Wine réussi sur main](https://github.com/Honneyhema/Pipeline-MLOps-multi-agents-equipe/actions/runs/49499033729).

Cette chaîne est écrite pour le jeu Wine. Elle est indépendante de la précédente : elle démontre la livraison de bout en bout sans dépendre d'un poste local. Le [test de rollback Kubernetes](https://github.com/Honneyhema/Pipeline-MLOps-multi-agents-equipe/actions/runs/49529904132) a été exécuté séparément sur une branche de test : v1 → v2 → v1, prédictions 0 → 1 → 0, et retour à l'empreinte du modèle v1.

## Tests

```bash
python -m pytest -q
```

Le [run CI sur main](https://github.com/Honneyhema/Pipeline-MLOps-multi-agents-equipe/actions/runs/49484684088) du 15/12/2026 compte 151 tests passés et 1 ignoré (le test ignoré demande `fairlearn`). Les tests n'ont besoin ni de Silo ni de Kubernetes (stockage en mémoire et faux S3). Utiliser `python -m pytest` et non `pytest` seul, qui peut pointer vers un autre environnement Python. La CI GitHub Actions les lance, puis la baseline sur wine, puis le lint et le build de l'interface.

Pour des fichiers difficiles (latin-1, doublons, classe à un exemple, cible aléatoire, une seule colonne…) :

```bash
python -m scripts.make_surprise_csvs
```

## Résultats mesurés

Comparaison avec une baseline non agentique (`python -m baseline.compare`, détail dans [`docs/COMPARISON.md`](docs/COMPARISON.md)). Même nettoyage, même jeu de test.

| Dataset | Métrique | Baseline | Agentique | Décision du gate |
|---|---|---|---|---|
| wine | f1_macro | 0,9710 | 0,9710 | promote |
| diabetes | rmse | 53,7775 | 53,7775 | promote |
| adult | f1_macro | 0,7741 | 0,8100 | **reject** (bruit 9,2 % pour un maximum de 5 % ; parité démographique 0,213 pour un maximum de 0,20) |

- Sur wine et diabetes, le même modèle linéaire est choisi : pas de gain de précision. L'apport des agents est le **contrôle** (5 vérifications automatiques contre 0) et le rejet là où la baseline aurait déployé.
- Les jeux de test sont petits (36 lignes pour wine) : les écarts de quelques points ne sont pas significatifs.
- La colonne « Agentique » et la décision du gate viennent du pipeline complet. Le cas wine a été rejoué le 14/12/2026 depuis un clone vierge de ce dépôt, sur une infrastructure vide : mêmes empreinte de données et mêmes chiffres (f1_macro 0,9710), approbation humaine, déploiement Kubernetes puis prédictions correctes sur `/predict`.
- **Critère d'équité retenu dans ce dépôt** : seuils fixes en classification binaire (parité démographique ≤ 0,20, égalité des chances ≤ 0,30) et écart relatif ≤ 0,25 en multiclasse. Avec ces seuils, adult est rejeté (voir ci-dessus). Un critère d'équité relatif a été étudié dans le dépôt de prototype d'Ahmat ; il n'a pas été intégré ici.

## Structure

| Dossier | Rôle |
|---|---|
| `core/` | contrat, stockage, lecture CSV, profilage, modélisation, LLM, registre, QA, gate et approbation |
| `agents/` | Data, Training, QA, Release |
| `orchestrator/` | graphe LangGraph en deux phases (analyse, puis release après approbation) |
| `api/` | API de contrôle (FastAPI) utilisée par l'interface |
| `frontend/` | interface React (Vite) |
| `serving/`, `k8s/` | API de prédiction générique, image Docker, manifestes Kubernetes |
| `baseline/` | version non agentique et script de comparaison |
| `config/` | seuils du quality gate |
| `scripts/` | dépôt des datasets, diagnostics, approbation, CSV de test |
| `tests/` | tests |
| `.github/workflows/` | CI (`pipeline.yml`) et livraison avec approbation (`wine-approbation-equipe.yml`) |

## Équipe et contributions

Chaque membre a poussé sa partie sous son propre compte, par Pull Request relue par un autre membre ; `git log --author=...` donne le détail. Le code de départ de plusieurs blocs vient du prototype d'Ahmat : les commits concernés portent un trailer `Co-authored-by`, ce qui fait apparaître Ahmat comme co-auteur de ces commits dans les statistiques GitHub.

| Membre | Parties | Détail |
|---|---|---|
| Ahmat Issa Sougui | Agent QA, quality gate, approbation humaine, orchestrateur LangGraph, livraison GitHub Actions | Orchestrateur, agent QA, contrôle qualité et approbation humaine (PR #3), et démo de livraison Wine sur Kubernetes (PR #6). |
| Hereta Mahamane | Agents Data et Training, profilage, modélisation, mode LLM ; gestion du dépôt | Profilage, nettoyage sans fuite de données, détection de la tâche, liste blanche d'algorithmes, validation croisée à 5 plis et suivi MLflow ; mode LLM encadré (liste blanche, repli sur les règles, testé avec un faux client) : PR #1, 80 tests. Le code de départ vient du dépôt d'Ahmat (commits avec `Co-authored-by`) : relu, testé et adapté. Gestion du dépôt : socle commun, protection de `main`, revue et fusion des PR #2 à #7, test de bout en bout sur clone vierge le 14/12. |
| Josué Clément Adama Sagna | Agent Release, API de prédiction, Kubernetes, interface React, baseline, CI, API de contrôle | PR #2 : Agent Release (Docker, Kubernetes, test de fumée, rollback), API de prédiction, manifestes `k8s/`, interface React, baseline non agentique et comparaison, CI. PR #4 : API de contrôle FastAPI. PR #5 : correctif du rollback d'une première release (le registre ne garde plus de pointeur « production » après un échec). Corrections de la documentation. |

## Limites connues

- Données tabulaires CSV uniquement ; pas d'images, de texte, de séries temporelles ni d'apprentissage non supervisé.
- **Une seule exécution à la fois**, et **un seul modèle en ligne** : chaque release remplace le précédent.
- L'API de contrôle n'a pas d'authentification : usage local uniquement (ne pas l'exposer avec `--host 0.0.0.0`).
- Les identifiants de démonstration de Silo (`minioadmin`) sont écrits en clair dans `k8s/deployment.yaml` ; un déploiement réel devrait les fournir par un `Secret` Kubernetes.
- Le mode `llm` est implémenté et testé avec un faux client, mais n'a pas été exercé avec un fournisseur réel ; un LLM n'étant pas déterministe, la reproductibilité y est moins forte qu'en mode `rules`.
- L'Agent Training dépend de la disponibilité du serveur de suivi MLflow : seule l'écriture des artefacts est tolérante aux pannes.
- Une colonne numérique d'entiers tous distincts est retirée comme « identifiant », même si elle est utile. Elle apparaît dans « Colonnes retirées ».
- Les doublons ne sont supprimés que s'ils représentent au plus 10 % des lignes ; au-delà ils sont conservés et l'évaluation peut être optimiste.
- Les colonnes sensibles servent à **mesurer** l'équité, pas à la corriger.
- **Le déploiement local par Release cible le Kubernetes de Docker Desktop** (voir Prérequis). La démo GitHub Actions utilise séparément un cluster kind temporaire.
- **Le conteneur MLflow installe ses dépendances au démarrage** (`pip install`) : un accès Internet est nécessaire, et il faut attendre environ une minute que le service soit « healthy ».
- Les buckets Silo doivent être créés à la main au premier lancement (voir Démarrage).
- La livraison par GitHub Actions est écrite pour le jeu Wine et déploie sur un cluster `kind` éphémère ; elle ne remplace pas le déploiement local sur Docker Desktop. Sa validation repose sur la désignation des relecteurs de l'environnement `mlops-deployment` dans les réglages du dépôt.
