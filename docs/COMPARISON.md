# Comparaison agentique et baseline

Même nettoyage, même jeu de test. La baseline utilise un seul modèle linéaire fixe, sans validation croisée, sans contrôle qualité, sans gate et sans approbation. « Temps agentique » = calcul automatique (données, entraînement, QA, gate), hors attente humaine.

| Dataset | Tâche | Métrique | Baseline | Agentique | Modèle baseline | Modèle agentique | Décision | Contrôles (échoués) | Temps baseline (s) | Temps agentique (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| wine | multiclass | f1_macro | 0.9710 | 0.9710 | logistic_regression | logistic_regression | baseline : aucune (déploie toujours) ; agentique : promote | 0 contre 5 (0) | 0.8 | 14.0 |
| diabetes | regression | rmse | 53.7775 | 53.7775 | ridge | ridge | baseline : aucune (déploie toujours) ; agentique : promote | 0 contre 5 (0) | 0.2 | 8.0 |
| adult | binary | f1_macro | 0.7741 | 0.8100 | logistic_regression | hist_gradient_boosting | baseline : aucune (déploie toujours) ; agentique : reject | 0 contre 5 (2) | 5.6 | 41.0 |
