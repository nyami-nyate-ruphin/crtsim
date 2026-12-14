# Résultats v2.1 — analyse pré-enregistrée

## Provenance

- **Plan d'analyse :** `ANALYSIS_PLAN_v2.1.md`, en trois commits successifs :
  - `cdfbf7f` : version initiale ;
  - `54d91f9` : révision avant lancement ;
  - `6a58906` : amendement A1, qui fixe la marge d'équivalence à ±5 points.
- **Réglage :** `TUNING_v2.1.md`, commit `0bdfcfa`.
- **Données :**
  - exp06, comparaison principale : 600 exécutions ;
  - exp07, contrôles aléatoires : 600 exécutions.
  - Graines 200 à 229, jamais utilisées auparavant. Une seule empreinte de code (`0a9436c24eef`) pour les 1 200 exécutions. Aucune exclusion.
- **Analyse :** `python scripts/analyse_v21.py results`, script figé avant les exécutions. Les sorties brutes sont dans `figures/v21/`.

Sauf mention « exploratoire », chaque résultat ci-dessous est un test pré-enregistré, avec correction de Holm à l'intérieur de sa famille.

## H1 (principale) — bandit contre XGBoost, à règle de répartition, information et budget égaux

Différence de regret, bandit~fair − xgboost~dual, en points de l'oracle. Une valeur négative est en faveur du bandit. n = 30 graines appariées.

| Scénario | Différence | IC 95 % | p (Holm) | TOST ±5 (Holm) | Conclusion |
|---|---|---|---|---|---|
| S0 (stable) | −1,1 | [−5,6 ; 3,3] | 1,00 | 0,21 | indéterminé |
| S1 (une rupture) | −2,7 | [−7,2 ; 1,8] | 0,93 | 0,30 | indéterminé |
| S2 (ruptures fréquentes) | **−7,0** | [−10,2 ; −3,8] | **0,001** | — | **différence en faveur du bandit** |
| S3 (dérive) | −0,8 | [−5,6 ; 4,1] | 1,00 | 0,21 | indéterminé |
| S4 (ruptures récurrentes) | −2,3 | [−6,3 ; 1,6] | 0,93 | 0,27 | indéterminé |

- **Différence établie :** dans le scénario aux ruptures fréquentes (S2), le bandit fait mieux que XGBoost doté de la même règle de répartition, de 7,0 points.
- **Ailleurs, rien n'est tranché.** Toutes les estimations penchent légèrement en faveur du bandit, mais l'équivalence à ±5 points n'est pas établie, et aucune absence de différence n'est lue comme une équivalence.
- **Sensibilité :** à ±10 points, l'équivalence est établie en S0, S1, S3 et S4. À ±3 points, elle n'est établie nulle part.

## H2 — effet de la règle de répartition sur XGBoost

Différence xgboost~dual − xgboost (seuils), en points de regret :

| Scénario | S0 | S1 | S2 | S3 | S4 |
|---|---|---|---|---|---|
| Différence | +2,3 | +0,8 | **+5,3** | +0,8 | +2,4 |
| p (Holm) | 0,82 | 1,00 | **0,002** | 1,00 | 0,72 |

- Les prix duaux n'améliorent pas XGBoost. Ils le dégradent en S2, de 5,3 points.
- Le bénéfice des prix mesuré en v2 pour le bandit (17 à 19 points) ne se transpose donc pas à XGBoost.
- Explication probable (non testée) : XGBoost estime le gain de chaque circuit de façon grossière (taux d'irrégularité prédit × rapport de détection moyen × montant moyen), alors que le bandit apprend un modèle par circuit.

## H3 — effet de l'information disponible pour XGBoost

Différence xgboost~dual_context − xgboost~dual, en points de regret. Une valeur positive signifie que XGBoost fait moins bien avec seulement le contexte du bandit.

| Scénario | S0 | S1 | S2 | S3 | S4 |
|---|---|---|---|---|---|
| Différence | +7,8 | +9,1 | +1,9 | +6,6 | +6,8 |
| p (Holm) | 0,28 | 0,15 | 0,51 | 0,28 | 0,28 |

- Réduit au contexte du bandit et privé des résultats des rouges d'office, XGBoost perd de 2 à 9 points.
- Aucune de ces différences n'est significative après correction : la variabilité entre graines est forte (IC à 95 % d'environ ±8 points).
- L'effet de l'information reste donc plausible mais non établi.

## H4 — perte au moment du changement

Différence bandit~fair − xgboost~dual, en points. La perte au choc est le pic de l'écart après le changement moins l'écart des 8 semaines précédentes.

| Scénario | S1 | S2 | S3 | S4 |
|---|---|---|---|---|
| Différence | +4,1 | **+2,5** | **+11,1** | **+5,3** |
| p (Holm) | 0,18 | **0,006** | **0,006** | **0,002** |

**L'hypothèse pré-enregistrée est contredite.** Mesurée ainsi, la perte au choc est plus forte pour le bandit que pour XGBoost en S2, S3 et S4. L'indice de la v2 (graines 100 à 109) allait dans l'autre sens.

**Lecture (exploratoire, non pré-enregistrée).** La mesure part du niveau de chaque agent avant le changement.
- Avant le changement, le bandit est déjà meilleur : son écart est plus bas de 2 à 7 points (−7,4 en S2, p < 0,001).
- Au pic, les deux agents sont au même niveau : la différence va de −5,0 à +5,1 points, et seul S2 est significatif, en faveur du bandit.
- Le bandit perd donc davantage parce qu'il part de plus haut, pas parce qu'il finit plus bas.
- Conséquence : cette mesure favorise un agent moins bon avant le changement. Il faudra la remplacer, ou la compléter, dans un prochain protocole (par exemple par l'écart au pic et l'écart cumulé sur les semaines qui suivent le changement). Le résultat pré-enregistré reste publié tel quel.

**Récupération (exploratoire).** Taux de ruptures non récupérées, bandit contre XGBoost : 4/30 contre 6/30 en S1, 43/210 contre 35/210 en S2, 2/30 contre 2/30 en S3, 11/90 contre 7/90 en S4. Aucune différence n'est significative (Fisher, p de 0,38 à 1).

## H5 — coût et valeur des contrôles aléatoires (bandit, sans alarme)

| Mesure | ε = 0 | 1 % | 2 % | 5 % | 10 % | Pente, p (Holm) |
|---|---|---|---|---|---|---|
| Regret, S0 (%) | 56,3 | 56,5 | 55,6 | 57,4 | 58,5 | p = 0,046 |
| Regret, S4 (%) | 59,6 | 60,1 | 60,3 | 61,4 | 62,6 | p = 0,002 |
| Erreur de l'estimation pondérée, S0 | — | 0,45 | 0,44 | 0,36 | 0,27 | p < 0,001 |
| Erreur de l'estimation naïve, S0 | 0,142 | 0,144 | 0,145 | 0,130 | 0,127 | p < 0,001 |

**Coût.**
- Le regret croît avec ε. À ε = 10 %, la hausse est significative en S0 (+2,2 points) et en S4 (+3,1 points) ; elle ne l'est pas en S1 (+1,4) ni en S2 (+0,8).
- À 1 % et 2 %, le coût total ne se distingue pas de zéro (de −1,9 à +0,8 point).
- **Le coût direct est faible.** Il vaut environ 0,004 unité par contrôle aléatoire : c'est le gain espéré du circuit que l'agent aurait choisi, moins celui du contrôle tiré au hasard, pour la même déclaration.
- **Le coût total est deux à quatre fois plus élevé** à ε = 10 % : de 0,006 à 0,018 unité par contrôle. L'écart vient surtout de la capacité consommée : un contrôle aléatoire prend la place d'un contrôle ciblé plus tard dans la semaine.
- Le coût direct seul sous-estime donc le prix de l'exploration.

**Valeur d'information.**
- L'erreur de l'estimation pondérée (sans biais) baisse nettement avec ε, d'environ 0,45 à 0,27–0,35.
- Même à 10 %, elle reste plus élevée que celle de l'estimation naïve (0,13 à 0,28). Celle-ci est biaisée par la sélection, mais beaucoup moins variable.
- L'exploration réduit aussi un peu l'erreur de l'estimation naïve, d'environ 0,01 à 0,02.

**Résilience.** Aucun effet de ε sur la perte au choc (p corrigé = 1 dans les trois scénarios de rupture).

## Comparaison avec la référence v1 (exploratoire, non pré-enregistrée)

Le bandit équitable (sans contrôles aléatoires) a été comparé à XGBoost avec ses seuils habituels, c'est-à-dire la référence de la v1 avec toute l'information.
- Aucune différence significative.
- Équivalence à ±5 points (TOST corrigé, p = 0,046) en S0, S2, S3 et S4 ; S1 reste indéterminé.

L'avance de 10,7 points de XGBoost en S0, observée en v2, ne se retrouve pas à conditions égales. Elle tenait vraisemblablement au coût des mécanismes d'adaptation du bandit de la v2 (contrôles aléatoires, exploration renforcée après alarme). Ce résultat est exploratoire et devra être confirmé.

## Ce que l'article 2 peut écrire

1. **À règle de répartition, information et budget égaux**, le bandit contextuel fait mieux que XGBoost quand les ruptures sont fréquentes (S2 : −7,0 points ; IC à 95 % [−10,2 ; −3,8]). Dans les autres scénarios, aucune différence n'est établie, et aucune équivalence à ±5 points non plus.
2. **Les prix duaux sont un composant du bandit, pas une amélioration générale.** Ils aident le bandit (v2 : 17 à 19 points) mais pas XGBoost (S2 : +5,3 points).
3. **La résilience immédiate n'est pas démontrée.** La mesure pré-enregistrée la contredit. Une analyse exploratoire montre que cela tient à la définition de la mesure : le bandit part d'un niveau meilleur avant le changement, et les deux agents atteignent le même pic.
4. **Les contrôles aléatoires ont un coût mesurable dès 10 %**, surtout par la capacité qu'ils occupent. Leur estimation sans biais de la fraude reste trop imprécise, même à 10 %, pour l'emporter sur l'estimation naïve. Sur des données réelles, l'exploration se justifie d'abord par la mesure de la fraude cachée, pas par l'apprentissage du ciblage.
