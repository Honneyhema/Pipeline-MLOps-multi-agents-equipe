# Rapport de projet : Pipeline MLOps multi-agents pour données tabulaires supervisées

## 1. Introduction

Ce projet vise à automatiser, au moyen d'agents spécialisés, le cycle de vie d'un modèle d'apprentissage supervisé sur des données tabulaires (CSV) : ingestion, profilage et nettoyage, entraînement et sélection de modèles, contrôle qualité (QA), évaluation par un *quality gate* relatif, approbation humaine, puis déploiement sous forme d'API de prédiction avec possibilité de retour arrière (*rollback*).

Le périmètre retenu couvre les **datasets tabulaires (CSV)** en **apprentissage supervisé** : classification binaire, classification multiclasse et régression. Les autres modalités (images, texte brut, audio, séries temporelles) et l'apprentissage non supervisé sont hors périmètre afin de concentrer l'effort sur la fiabilité du pipeline, la gouvernance (gate et validation humaine), le déploiement, la CI/CD et la comparaison avec une approche non agentique.

Le contrat d'interfaces (`docs/CONTRACT.md` et `core/contract.py`) répartit le travail en blocs entre les trois membres de l'équipe (données/modèle, contrôle, livraison, composants partagés) ; la découpe modulaire est conservée et la traçabilité de chaque contribution est assurée par l'historique Git.

---

## 2. Méthodologie

### 2.1 Infrastructure et stockage
* **Stockage objet S3 (Silo / MinIO)** : les buckets (`raw-data`, `clean-data`, `model-registry`, `pipeline-runs`, `mlflow`) stockent les jeux de données bruts et nettoyés, les modèles candidats et promus, les métadonnées, les schémas d'entrée, les états d'exécution (`state.json`) et les décisions d'approbation (`approval.json`). Le passage à **Silo** (fork compatible S3) a été nécessaire face à l'indisponibilité de l'image communautaire `minio/minio`.
* **Fiabilité S3 sous Docker Desktop / Windows** : dans `core/storage.py`, l'écriture passe par `upload_file` via un fichier temporaire avec gestion des délais et reprises sur nouvelle connexion, les appels `put_object` ou `upload_fileobj` multi-threadés ayant montré des échecs intermittents (`ReadTimeoutError` / `ConnectionClosedError`) dans cet environnement.
* **Suivi des expérimentations** : **MLflow** journalise les paramètres, métriques et artefacts (`s3://mlflow/`).
* **Développement local et déploiement** : **Docker Compose** orchestre les services locaux (Silo et MLflow), tandis que **Kubernetes** (`docker-desktop`) héberge le service de prédiction (`mlops-model-api`).

### 2.2 Architecture multi-agents et gouvernance
* **Chaîne d'agents et orchestrateur LangGraph** :
  * **Phase A** : `Data` → `Training` → `QA` → `Gate`. Si le *gate* rejette (`reject`), l'exécution s'arrête en statut `REJECTED` ; s'il promeut (`promote`), l'exécution passe en `WAITING_APPROVAL`.
  * **Phase B** : après enregistrement de la décision humaine dans `approval.json` (`approved` ou `rejected`), la reprise déclenche `Release` (si approuvé) vers `SUCCEEDED`, ou marque `REJECTED`. Toute `AgentError` ou exception non gérée fait passer l'état en `FAILED` et déclenche une notification.
* **Règles de sécurité et séparation des responsabilités** :
  * Chaque agent lit l'état partagé (`PipelineState`) mais n'écrit que sa propre section ainsi que sa liste de décisions (`decisions`).
  * L'**approbation humaine** est toujours requise avant la mise en production, même lorsque le *gate* est favorable.
  * Seul l'**Agent Release** peut modifier le cluster Kubernetes, et uniquement si `gate["decision"] == "promote"` et `approval["status"] == "approved"` (avec vérification de cohérence du `dataset_hash`).

### 2.3 Rigueur ML, découpage et *quality gate* relatif
* **Absence de fuite de données** : l'Agent Data effectue uniquement des nettoyages sans fuite (doublons modérés, colonnes constantes ou identifiants potentiels, valeurs invalides, en protégeant les colonnes sensibles déclarées). L'imputation, l'encodage et la mise à l'échelle sont intégrés dans le `Pipeline` scikit-learn appris sur le jeu d'entraînement uniquement.
* **Découpage unique** (`core/split.py`) : graine `42`, `20 %` en test, stratification en classification (avec rejet explicite si une classe compte moins de 2 exemples après filtrage des classes rares à 1 exemple).
* **Évaluation QA et *quality gate* relatif** : les modèles sont comparés à un modèle trivial (*Dummy*), testés sous bruit gaussien sur les variables numériques, évalués sur la dérive train/test (tests statistiques SciPy : Kolmogorov-Smirnov pour le numérique, khi-deux pour le catégoriel) et sur l'équité (définitions alignées sur Fairlearn lorsque des `sensitive_features` sont fournies). Les critères de performance de `config/quality_gate.yaml` sont **relatifs** plutôt que figés sur un score absolu (gain minimal sur le modèle *Dummy*, perte maximale par rapport au modèle en production, perte maximale sous bruit) ; en classification binaire, l'équité est en revanche jugée sur des seuils fixes de différence entre groupes (parité démographique ≤ 0,20, équité des cotes ≤ 0,30).
* **Mode `rules` vs mode `llm`** : le mode déterministe `rules` est utilisé et validé ; le mode `llm` (résumé numérique du profil uniquement, validation par liste blanche et repli automatique sur `rules`) est implémenté dans `core/llm.py` et testé avec un faux client, mais aucun fournisseur réel n'est branché.

### 2.4 Serving, Release automatisée, API de contrôle, interface et CI
* **API de prédiction générique (`serving/app.py`)** : exposant `/health`, `/schema` et `/predict` (avec validation stricte des colonnes et retour `422` si des colonnes manquent), pilotée par `MODEL_URI` et le schéma du modèle.
* **Release et rollback automatique (`agents/release_agent.py`)** : promotion dans le registre + mise à jour de `production.json` (conservant `previous`), build Docker, déploiement progressif Kubernetes (`kubectl rollout status`), test de fumée via `port-forward` et **rollback automatique** (restauration de `production.json` et du déploiement K8s) en cas d'échec.
* **API de contrôle (`api/main.py`) et interface React (`frontend/`)** : dépôt de CSV avec aperçu et confirmation de la cible, suivi des runs, décision humaine (`approved` / `rejected`), relais vers l'API de prédiction, et script `baseline/compare.py` produisant `docs/COMPARISON.md`.
* **CI/CD (`.github/workflows/pipeline.yml`)** : exécution automatisée des tests (`pytest` sans dépendance à Silo/Kubernetes via stockage mémoire et `moto`), de la baseline sur `wine`, ainsi que du *lint* et du *build* de l'interface React.

---

## 3. État de l'art

Cette section synthétise les notions de référence à approfondir dans la version finale du rapport :
* **MLOps et gouvernance de cycle de vie** : gestion des versions de données et de modèles, registres d'artefacts, *quality gates* automatisés, déploiements progressifs et mécanismes de *rollback*.
* **Écosystème outillé** : MLflow pour le suivi d'expériences et d'artefacts, stockage objet compatible S3, et orchestration de workflows/agents (ex. LangGraph).
* **Contrôle qualité, dérive et équité** : tests statistiques de dérive de distribution, métriques d'équité algorithmique (parité démographique, égalité des chances, écarts relatifs de performance) et limites des mesures *a posteriori* sans correction en amont.
* **AutoML vs pipelines agentiques gouvernés** : outils d'AutoML axés sur la recherche de modèles et d'hyperparamètres, comparés à une architecture multi-agents orientée contrôle, traçabilité des décisions et validation humaine.

---

## 4. Résultats et discussion

### 4.1 Comparaison Baseline non agentique vs Pipeline agentique (`docs/COMPARISON.md`)

| Dataset | Tâche | Métrique | Baseline | Agentique | Modèle baseline | Modèle agentique | Décision | Contrôles (échoués) | Temps baseline (s) | Temps agentique (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| `wine` | multiclasse | `f1_macro` | 0,9710 | 0,9710 | `logistic_regression` | `logistic_regression` | baseline : aucune (déploie toujours) ; agentique : `promote` | 0 contre 5 (0) | 0,8 | 14,0 |
| `diabetes` | régression | `rmse` | 53,7775 | 53,7775 | `ridge` | `ridge` | baseline : aucune (déploie toujours) ; agentique : `promote` | 0 contre 5 (0) | 0,2 | 8,0 |
| `adult` | binaire | `f1_macro` | 0,7741 | 0,8100 | `logistic_regression` | `hist_gradient_boosting` | baseline : aucune (déploie toujours) ; agentique : `reject` | 0 contre 5 (2) | 5,6 | 41,0 |

* **Précision vs gouvernance** : sur `wine` et `diabetes`, la baseline et le pipeline agentique sélectionnent le même modèle linéaire et obtiennent des scores identiques. Sur `adult`, la sélection par validation croisée permet au pipeline agentique de gagner `+0,0359` en `f1_macro` (`0,8100` vs `0,7741` avec `hist_gradient_boosting`), mais le *gate* rejette le modèle en raison d'une dégradation sous bruit (`9,2 %` vs seuil `5 %`) et d'un écart de parité démographique (`0,213` vs seuil `0,20`). Là où la baseline « déploierait » systématiquement sans contrôle, l'approche agentique documente et bloque les modèles non conformes aux critères.
* **Coût temporel et taille des jeux de test** : le temps de calcul automatique du pipeline agentique (`8,0 s` à `41,0 s`) est supérieur à celui de la baseline (`0,2 s` à `5,6 s`), ce qui reflète la validation croisée multi-candidats et les contrôles QA. Par ailleurs, la taille réduite de certains jeux de test (ex. `36` lignes en test pour `wine`) invite à interpréter prudemment les faibles écarts numériques.

### 4.2 Autres expérimentations, cas limites et validation système
* **Datasets complémentaires** : `california_housing` a été rejeté par le *gate* (perte sous bruit de `37,3 %` au-delà du seuil de `10 %`), tandis que `iris` (`v2`) a été promu, approuvé et vérifié via l'API de prédiction.
* **Cas « surprise » et robustesse** : les cas 03 (classe rare à 1 exemple retirée avec avertissement avant découpage), 06 (cible aléatoire rejetée par le *gate*) et 07 (fichier à une seule colonne rejeté dès l'aperçu) sont complétés par les cas 01 (latin-1 / ;, f1_macro = 0,8806), 02 (300/450 doublons conservés avec avertissement d'évaluation potentiellement optimiste, f1_macro = 0,8328), 04 (30 lignes, f1_macro = 1,0000 sur un jeu test de 6 lignes), 05 (date_inscription et commentaire écartés, f1_macro = 0,8166) et 08 (client_ref écarté, f1_macro = 0,7333), tout en illustrant la suppression abusive de revenu sur 01, 04 et 08.
* **Déploiement Kubernetes et rollback** : le déploiement de `mlops-model-api` sur Kubernetes (`wine v1`) a été vérifié par tests de fumée (`/health`, `/schema`, `/predict` valide et `422` sur entrée incomplète), et le mécanisme de *rollback* automatique de `release_agent.py` a été validé en simulant un échec du test de fumée (restauration de `production.json` et du déploiement Kubernetes).
* **Tests automatisés et CI** : les tests unitaires et d'intégration passent localement (y compris sans Silo ni MLflow), et la CI GitHub Actions exécute les tests Python, la baseline sur `wine` ainsi que le *lint* et le *build* React.

### 4.3 Limites identifiées
* **Périmètre et exploitation** : données tabulaires CSV uniquement, une exécution active à la fois, un seul modèle servi à la fois dans le cluster (`mlops-model-api`), absence d'authentification sur l'API de contrôle (usage local uniquement), et mode `llm` testé uniquement avec un faux client (aucun fournisseur réel branché).
* **Heuristiques de données** : la détection des colonnes de type identifiant peut écarter à tort des variables entières à forte cardinalité (ex. un revenu en entiers), les doublons au-delà de `10 %` sont conservés avec avertissement, et l'équité est mesurée sans correction automatique des biais dans les données ou prédictions.

---

## 5. Conclusion et perspectives

Le pipeline MLOps multi-agents est opérationnel de bout en bout, depuis l'ingestion et le profilage d'un CSV jusqu'au déploiement sur Kubernetes après approbation humaine, avec une baseline comparative, une API de contrôle, une interface React et une CI automatisée.

Les prochaines étapes portent sur l'amélioration de l'ergonomie et du design mobile de l'interface React, l'achèvement de l'analyse des cas limites restants (et de la détection des colonnes identifiants), l'enrichissement bibliographique de l'état de l'art, et le branchement d'un fournisseur LLM réel derrière le module encadré `core/llm.py` ainsi que d'un déploiement cloud managé.

