# Plan d'analyse pré-enregistré — crtsim v2.1

Ce plan fixe les hypothèses, les mesures, les tests et les décisions avant les exécutions confirmatoires. Il est daté par son commit git. Tout ce qui n'y figure pas est présenté comme exploratoire.

## 1. Pourquoi ce plan

L'analyse de la v2 (exp02, graines 100 à 109) a servi à formuler les hypothèses. Elle ne peut donc pas les confirmer. Deux constats en découlent :

- **Résultats qui tiennent.**
  - XGBoost fait mieux que le bandit en situation stable : +10,7 points de regret, p corrigé = 0,014.
  - Les prix duaux réduisent le regret de 17 à 19 points.
- **Résultats qui ne tiennent pas après correction.** La moindre perte du bandit au moment de la rupture (p = 0,02 en S1 et en S2) n'est plus significative après correction de Holm sur les quatre scénarios (p = 0,08). La résilience immédiate reste donc une hypothèse.

## 2. Hypothèses

| Famille | Hypothèse | Comparaison | Mesure | Scénarios |
|---|---|---|---|---|
| **H1 (principale)** | À information, budget et règle de répartition égaux, le regret du bandit diffère de celui de XGBoost. On teste aussi leur équivalence. | bandit~fair − xgboost~dual | regret (% de l'oracle) | S0 à S4 |
| **H2** | La règle de répartition change le regret de XGBoost. | xgboost~dual − xgboost (seuils) | regret | S0 à S4 |
| **H3** | Restreindre XGBoost à l'information du bandit change son regret. | xgboost~dual_context − xgboost~dual | regret | S0 à S4 |
| **H4** | Le bandit perd moins que XGBoost au moment d'une rupture. | bandit~fair − xgboost~dual | perte au choc : pic de l'écart après la rupture − écart avant la rupture (éq. 19a et 19b) | S1 à S4 |
| **H5** | Les contrôles aléatoires ont un coût et une valeur d'information qui varient avec ε. | bandit, ε ∈ {0 ; 1 ; 2 ; 5 ; 10 %} | voir section 5 | S0, S1, S2, S4 |

## 3. Conditions de comparaison (les quatre asymétries de la v2, plus une cinquième)

| Asymétrie | Traitement en v2.1 |
|---|---|
| Règle de répartition | XGBoost reçoit la même règle que le bandit : gain espéré par circuit (probabilité d'irrégularité prédite × rapport de détection × montant moyen de la cellule − coût), puis les prix duaux. La variante à seuils de la v1 reste comme référence (H2). |
| Budget d'inspection | Pas de contrôles aléatoires dans la comparaison principale (bandit~fair : ε = 0). Mêmes capacités, mêmes rouges d'office et même oracle pour tous, graine par graine ; c'est vérifié dans exp02. |
| Réglage | Même budget de réglage pour les deux : 6 réglages chacun, sur les graines de réglage 1 à 4, en S0 et S1. Le réglage au plus faible regret moyen est retenu avant exp06. XGBoost : profondeur {3, 4, 6} × nombre d'arbres {100, 300}. Bandit : échelle de Thompson {0,02 ; 0,05 ; 0,1} × lissage des prix {0,5 ; 1}. |
| Information | XGBoost reçoit soit tous les attributs (xgboost~dual), soit exactement le contexte du bandit (xgboost~dual_context : profil, classe de l'importateur, classe du commissionnaire, régime, canal SYDONIA). C'est l'objet de H3. |
| Résultats des rouges d'office (asymétrie trouvée en préparant ce plan) | Le XGBoost de la v1 apprend aussi des résultats des rouges d'office, environ 35 étiquettes de plus par semaine, ce que le bandit ne fait pas. xgboost~dual les garde (même information que la v1) ; xgboost~dual_context les retire. |

## 4. Graines, taille et puissance

- **Graines nouvelles : 200 à 229, soit n = 30 appariées.** Elles n'ont jamais servi. Les graines 100 à 109 ont servi à formuler les hypothèses et les graines 1 à 4 au réglage.
- **Puissance attendue.** Projetée à partir des écarts-types appariés d'exp02, n = 30 détecte avec 80 % de puissance (α = 0,05) une différence de regret d'environ :
  - 2,2 points en S2 ;
  - 3,8 points en S4 et 4,4 points en S0 ;
  - 5,4 points en S1 et 5,5 points en S3.
- **Perte au choc.** Pour la différence observée en S1 et S2 (dz ≈ 0,9), il faut environ 18 graines avec une correction de Bonferroni sur 4 tests. n = 30 suffit.
- **Choix de n.** n = 30 est un compromis avec le calcul, qui dure environ 2 h 30 sur 2 cœurs. En S1 et S3, la marge d'équivalence (5 points) est à la limite de ce que le plan peut établir. Chaque test rapporte la plus petite différence que le plan détecte avec 80 % de puissance (`mde_80`), et non la puissance calculée après coup.

## 5. Mesures

- **Regret :** perte en % du rendement de l'oracle sur 104 semaines.
- **Perte au choc :** moyenne, sur les ruptures mesurables d'une exécution, du pic d'écart relatif moins l'écart des 8 semaines précédentes (éq. 19a et 19b).
- **H5, les contrôles aléatoires :**
  - **coût direct**, journalisé pour chaque contrôle aléatoire : gain espéré du circuit que l'agent aurait choisi, moins gain espéré du contrôle tiré au hasard. On le rapporte par contrôle et en % de l'oracle ;
  - **coût total :** différence de regret avec ε = 0, sur les mêmes graines. Elle inclut les effets sur les capacités et sur l'apprentissage ;
  - **valeur d'information :** erreur de l'estimation naïve et de l'estimation pondérée (somme des écarts absolus sur les profils), et perte au choc.

## 6. Tests et décisions

- **Tests.** Test t apparié par scénario, Wilcoxon en contrôle. Rapportés : différence moyenne, intervalle de confiance à 95 %, taille d'effet dz, p, p corrigé par Holm à l'intérieur de la famille, `mde_80`.
- **Équivalence (H1).** TOST avec une marge de ±5 points de regret. On conclut à l'équivalence dans un scénario si l'intervalle à 90 % tient dans [−5 ; +5] après correction de Holm des p du TOST sur les 5 scénarios.
- **H5.** Pente de chaque mesure en fonction de ε, avec un effet fixe par graine ; Holm sur les 4 scénarios, pour chaque mesure.
- **Exploratoire (signalé comme tel, sans correction) :** taux de récupération (Fisher), délais de détection.
- **Règles d'écriture.**
  - « Pas de différence détectée » n'est jamais écrit « équivalent » sans TOST réussi.
  - Une différence non significative après correction n'est pas présentée comme un résultat.

## 7. Ordre d'exécution

1. Réglage : `tune01_xgboost`, `tune02_bandit` (96 exécutions). Les réglages retenus sont écrits dans `configs/agents/` et commités avant l'étape 2.
2. `exp06_fair_comparison` : 5 scénarios × 4 agents × 30 graines = 600 exécutions.
3. `exp07_exploration` : 4 scénarios × 5 valeurs de ε × 30 graines = 600 exécutions.
4. `python scripts/analyse_v21.py results` : le script est figé dans ce même commit.

## 8. Ce qui reste hors de ce plan

- Le clustering des profils (v4, article 3).
- PPO avec démarrage par imitation de la règle de canal.
- L'adversaire de la v3.
