# Réglage v2.1 (étape 1 du plan ANALYSIS_PLAN_v2.1.md)

## Conditions

- **Code exécuté :** commit `54d91f9d8f0d0105a4db0235320f77007afd37ba` (révision du plan avant lancement), empreinte du code `0a9436c24eef`. Toutes les exécutions portent la même empreinte et le même commit.
- **Graines de réglage :** 1 à 4, en S0 et S1, soit 8 exécutions de 104 semaines par réglage. Aucune des graines 200 à 229 n'a été utilisée.
- **Budget :** 6 réglages pour chaque agent.
- **Critère fixé avant le réglage :** le regret moyen le plus faible sur les 8 exécutions. Il n'a pas été modifié après observation.
- **Résultats complets :** `tuning/tuning_runs_v2.1.csv`, une ligne par exécution, réglages non retenus compris.
- **Statut :** ces résultats servent au réglage seulement. Ils ne constituent pas une validation des performances.

## XGBoost (`tune01_xgboost`, répartition par prix duaux, toute l'information)

| Profondeur | Arbres | Regret moyen (%) | Écart-type | S0 | S1 |
|---|---|---|---|---|---|
| **4** | **100** | **54,1** | 7,2 | 53,2 | 55,0 |
| 3 | 100 | 55,3 | 11,5 | 54,0 | 56,6 |
| 6 | 100 | 63,5 | 10,4 | 62,5 | 64,4 |
| 3 | 300 | 65,7 | 12,9 | 64,0 | 67,4 |
| 4 | 300 | 73,5 | 10,6 | 72,3 | 74,7 |
| 6 | 300 | 83,0 | 8,8 | 81,2 | 84,7 |

**Retenu :** profondeur 4, 100 arbres, c'est-à-dire les valeurs de la v1. Ce réglage s'applique aux trois variantes de XGBoost (seuils, prix duaux, contexte du bandit), pour que seules la règle de répartition et l'information diffèrent.

## Bandit (`tune02_bandit`, sans contrôles aléatoires)

| Échelle de Thompson | Lissage des prix | Regret moyen (%) | Écart-type | S0 | S1 |
|---|---|---|---|---|---|
| **0,02** | **1,0** | **59,0** | 18,1 | 60,2 | 57,7 |
| 0,05 | 0,5 | 59,2 | 12,1 | 59,7 | 58,7 |
| 0,05 | 1,0 | 59,2 | 11,7 | 60,6 | 57,9 |
| 0,02 | 0,5 | 64,4 | 13,3 | 64,5 | 64,3 |
| 0,1 | 0,5 | 65,4 | 8,2 | 65,3 | 65,5 |
| 0,1 | 1,0 | 66,6 | 9,7 | 67,1 | 66,0 |

**Retenu :** échelle 0,02, lissage 1,0, en application du critère.

Les trois premiers réglages se tiennent à 0,3 point, bien en deçà de l'écart-type de 12 à 18 points sur 8 exécutions. Le choix est donc un quasi ex aequo. Le réglage retenu est aussi le plus variable d'une graine à l'autre (écart-type de 18,1).

## Constats (réglage seulement)

1. **Le nombre d'arbres pèse plus que la profondeur.** Avec 300 arbres, XGBoost se dégrade nettement (+10 à +20 points). Il s'ajuste trop aux étiquettes sélectives, peu nombreuses au début. Le réglage par défaut de la v1 n'avantageait donc pas XGBoost.
2. **Pour le bandit, l'échelle d'exploration de Thompson compte plus que le lissage des prix.**
