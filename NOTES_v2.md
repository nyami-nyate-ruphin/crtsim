# Note de version v2 (crtsim 2.0.0)

## Ce que contient la v2

**Les agents du proposal**, chacun branché sur l'environnement de la v1 :

- **Bandit contextuel.** C'est un bandit linéaire à échantillonnage de Thompson, avec un modèle par circuit de contrôle (B, J, R). Son contexte réunit le profil, la classe de l'importateur, la classe du commissionnaire, le régime et le canal proposé par SYDONIA, plus deux interactions (profil × classe d'importateur, profil × canal).
  - Il estime la probabilité de trouver une irrégularité.
  - Il la multiplie par le montant moyen recouvré dans la cellule lorsqu'une irrégularité est trouvée.
- **DQN** de Stable-Baselines3.
- **PPO avec masque d'actions** (MaskablePPO de sb3-contrib).

**Mécanismes communs** aux trois agents (module `agents/adaptation.py`), chacun activable séparément pour l'ablation :

- **Prix par ressource λ_doc, λ_vis, λ_pca (éq. 17).**
- **Mémoire courte (éq. 20).**
  - Bandit : ses statistiques décroissent de γ = 0,97 par semaine, et chaque résultat est pondéré par γ^âge.
  - DQN : son tampon de rejeu garde 13 semaines, et 2 seulement après une alarme.
- **Alarme de dérive (éq. 21).** Elle combine deux tests :
  - le PSI sur la composition du flux ;
  - un test sur le taux d'irrégularités par cellule, sur une fenêtre de 4 semaines.
  - Une alarme raccourcit la mémoire (γ = 0,8) et porte l'exploration à 5 % pendant 4 semaines.
- **Contrôles aléatoires (éq. 22).** Ils prennent 2 % de chaque ressource, et l'estimateur pondéré par l'inverse de la probabilité de sélection en tire une estimation de la fraude (éq. 23).

**Résultats différés.** Aucun agent ne voit un résultat avant sa date de révélation, et un test le vérifie.
- Les résultats J et R arrivent en fin de semaine.
- Les résultats B arrivent 26 semaines plus tard. DQN les rattache alors à la transition d'origine dans son tampon. PPO apprend avec une récompense provisoire, l'estimation de la cellule.

**Nouvelles mesures.**
- Délai de détection et fausses alarmes (éq. 24).
- Biais de sélection des estimations : estimation naïve et estimation pondérée.
- Nombre de contrôles aléatoires.
- Prix λ de chaque semaine.
- Coût de calcul.

**Journal des décisions.** Il contient les trois prix et l'origine `random` pour les contrôles aléatoires.

## Tests

66 tests passent, sous Python 3.11 (versions de `environment.yml`) et sous Python 3.13. Les 10 nouveaux vérifient :

- que l'estimateur pondéré est sans biais (2 000 tirages) ;
- que le PSI reste plat sur un flux stable et dépasse 0,10 après une rupture de composition ;
- les prix duaux sur un cas calculé à la main ;
- les délais de détection et les fausses alarmes sur un cas calculé à la main ;
- les interrupteurs de l'ablation ;
- que le bandit n'apprend que des résultats révélés : B exactement δ_B semaines après la décision, J et R la même semaine, V jamais ;
- le déterminisme des trois agents, PyTorch compris ;
- la journalisation des contrôles aléatoires.

## Résultats

**Plan.** Chaque configuration est exécutée sur 10 graines (100 à 109), pendant 104 semaines de 1 000 déclarations. Les graines sont communes, donc tous les agents voient les mêmes déclarations.

### exp02 : agents de la v2 face aux références

Regret en % du rendement de l'oracle (moyenne ; ± demi-largeur de l'intervalle à 95 %, de 4 à 9 points selon l'agent et le scénario) :

| Agent | S0 | S1 | S2 | S3 | S4 |
|---|---|---|---|---|---|
| Bandit contextuel | 55,9 | 57,3 | 64,4 | 60,3 | 59,8 |
| XGBoost | 45,2 | 57,0 | 62,0 | 57,4 | 54,4 |
| DQN | 62,6 | 67,2 | 76,9 | 71,6 | 72,6 |
| Règle de canal | 70,2 | 82,1 | 91,0 | 84,9 | 82,1 |
| PPO | 99,3 | 99,7 | 99,7 | 99,7 | 99,5 |
| Aléatoire | 102,9 | 101,6 | 102,0 | 101,2 | 101,8 |

**Bandit et XGBoost.**
- Dans les scénarios avec ruptures (S1 à S4), le bandit fait jeu égal avec XGBoost : les écarts restent dans les intervalles.
- Sans rupture (S0), XGBoost fait mieux de 11 points.
- C'est après une rupture que le bandit se distingue (tableau ci-dessous, S1).

| S1 (rupture à la semaine 52) | Bandit | DQN | XGBoost | Règle de canal |
|---|---|---|---|---|
| Ruptures sans retour au niveau d'avant | 10 % | 10 % | 40 % | 70 % |
| Temps de récupération moyen | 8,1 sem. | 7,8 sem. | 11,7 sem. | — |
| Écart avant la rupture → pic | 52 → 77 | 60 → 90 | 42 → 88 | 72 → 100 |

- Le bandit perd 25 points au moment de la rupture, XGBoost 46.
- Le bandit revient à son niveau 9 fois sur 10, XGBoost 6 fois sur 10.
- C'est le premier résultat qui distingue un agent qui apprend en ligne d'un classifieur réentraîné.

**DQN.** Il est 7 à 12 points derrière le bandit, avec le même état et les mêmes prix.

**PPO n'apprend pas en 104 semaines.**
- Il converge vers le vert presque partout : en seconde année, il ne contrôle plus que 0,3 % des déclarations.
- La cause : les récompenses positives sont rares (environ 4 % de fraude, détection imparfaite), alors qu'un contrôle pris au hasard coûte plus qu'il ne rapporte en moyenne.
- Le gradient de la politique pousse donc vers le vert avant que l'agent ait appris à distinguer les cellules.
- Trois corrections n'ont pas suffi :
  - une récompense à variance réduite ;
  - une politique initiale calée sur les capacités ;
  - plus d'époques.
- Une piste reste ouverte : démarrer PPO en imitant la règle de canal (point 2 ci-dessous).

**Coût de calcul** (par exécution de 104 semaines, un cœur, Linux) :

| Agent | Durée |
|---|---|
| Bandit | 9 s |
| Règle de canal | 12 s |
| DQN | 20 s |
| XGBoost | 21 s |
| PPO | 30 s |

10 graines par configuration restent donc faciles. Le point ouvert 3 de la spécification est réglé.

### exp04 : ce que valent les prix (éq. 17)

Sans prix, l'agent contrôle jusqu'à épuisement de chaque capacité.

| Effet de la suppression des prix sur le regret | S0 | S2 |
|---|---|---|
| Bandit | +18,6 ± 5,5 points | +17,2 ± 3,1 points |
| DQN | +10,0 ± 4,6 points | +6,9 ± 5,7 points |

- Sans prix, le bandit utilise 100 % de la capacité documentaire, contre 91 % avec. Il dépense en début de semaine ce qui aurait servi à des déclarations plus risquées arrivées plus tard.
- C'est l'effet le plus net de la v2. Il soutient directement la formulation sous contrainte du proposal.

### exp03 et exp05 : les mécanismes d'adaptation (bandit)

Plan factoriel complet : mémoire × alarme × exploration, sur S0, S1, S2 et S4. Différences de regret appariées par graine, par rapport à la variante sans aucun mécanisme (en points ; ± demi-largeur à 95 %) :

| Variante | S0 | S1 | S2 | S4 |
|---|---|---|---|---|
| Mémoire seule (γ = 0,97) | +1,6 ± 3,1 | −0,4 ± 4,7 | −1,5 ± 2,8 | +1,7 ± 2,7 |
| Oubli seulement après une alarme (exp05) | +1,5 ± 1,5 | −1,2 ± 1,8 | −1,3 ± 2,7 | +1,0 ± 1,8 |
| Les trois mécanismes (configuration par défaut) | +6,6 ± 3,3 | +1,6 ± 4,4 | +2,5 ± 4,9 | +5,6 ± 3,0 |

**Ce qui ressort.**

1. **Telles que calibrées, les mécanismes coûtent plus qu'ils ne rapportent.** L'essentiel du coût vient des contrôles aléatoires.
   - Chaque contrôle aléatoire prend la place d'un contrôle ciblé.
   - Après une alarme, l'exploration passe de 2 % à 5 % pendant 4 semaines.
2. **L'oubli déclenché par l'alarme est la variante la plus prometteuse.** La mémoire reste complète (γ = 1) en temps calme, et γ = 0,8 pendant 4 semaines après une alarme.
   - Elle ne coûte que 1,5 point en S0.
   - Elle gagne 1,2 et 1,3 point en S1 et S2, sans que ce gain soit significatif.
   - Elle réduit la censure des récupérations : en S1, 1 rupture sur 10 n'est pas récupérée, contre 2 sur 10 sans mécanisme ; en S2, 11 sur 70, contre 18 sur 70.
3. **L'alarme seule ne change aucune décision.** Ses effets passent par la mémoire et par l'exploration ; elle ne fait que signaler.
4. **Le PSI ne voit rien dans S1 à S4.** Dans ces scénarios, une rupture déplace la fraude entre les profils, sans changer la composition du flux. Les détections viennent du test sur le taux d'irrégularités :
   - **S1 :** 8 à 9 ruptures sur 10 détectées, en 1 à 3,5 semaines selon la variante.
   - **S2 :** une rupture sur deux détectée.
   - **Fausses alarmes :** environ 0,7 par période de 52 semaines calmes.
   - **Conséquence :** le PSI ne servira que lorsque la fraude change aussi la composition du flux. C'est le cas de l'adversaire de la v3, dont deux voies d'évitement (reclassement vers un code SH en vert d'office, changement de commissionnaire) déplacent la composition.
5. **L'estimateur pondéré est sans biais mais trop bruité à 2 %.**
   - 2 % de chaque ressource représentent environ 2,6 contrôles aléatoires par semaine pour 8 cellules.
   - Son erreur (somme des écarts absolus sur les 8 cellules) vaut 0,37 à 0,57, contre 0,13 à 0,28 pour l'estimation naïve, pourtant biaisée par la sélection.
   - Pour qu'il serve, il faut plus de contrôles aléatoires, ou les mettre en commun sur plusieurs semaines. C'est l'arbitrage coût/connaissance que l'article doit chiffrer.

## Écarts à la spécification et à la formulation

1. **Règle des prix.**
   - **Ce qui a été retenu :** les prix sont les valeurs duales des capacités dans le programme linéaire de la semaine écoulée. Ce programme est calculé avec les estimations de l'agent, déjà mises à jour par ses résultats de la semaine, puis lissé à 0,5.
   - **Pourquoi :** la règle du sous-gradient (éq. 17) oscillait. Mesuré en part des décisions, un excès de demande pour une ressource rare (le contrôle a posteriori, 1 %) faisait monter le prix cent fois plus vite qu'un manque ne le faisait baisser. Même normalisée, elle laissait des capacités inutilisées.
   - **Ce qui reste :** la règle du sous-gradient est toujours disponible (`price_rule: subgradient`). La formulation devra décrire la règle duale (v2.5).
2. **Bandit.**
   - Il utilise l'échantillonnage de Thompson. Avec la borne supérieure de confiance (UCB), toutes les déclarations d'une même cellule obtenaient le même score : la cellule à la marge était prise en entier ou pas du tout.
   - Son contexte inclut le canal proposé par SYDONIA, un attribut observé de la déclaration.
   - Les réglages (échelle 0,05, lissage 0,5) ont été choisis sur les graines 1 à 4, distinctes des graines d'évaluation.
3. **DQN et PPO.**
   - Ils sont conduits semaine par semaine plutôt qu'avec `learn()`.
   - Ils apprennent sur un signal à variance réduite : irrégularité trouvée × montant moyen de la cellule, moins le coût. L'espérance est la même pour un état donné.
   - DQN apprend la récompense brute et soustrait les prix au moment de choisir. PPO apprend la récompense pénalisée, r − Σ λ_k u_k(a).
   - Les contrôles aléatoires sont exclus de l'apprentissage de PPO, car ils ne viennent pas de sa politique.
4. **Estimateur pondéré.** Il prend la forme du rapport (Hájek) au lieu de la forme de l'éq. (23), ce qui permet de n'utiliser que les résultats déjà révélés.
5. **Alarme.** Le test sur le taux d'irrégularités porte sur une fenêtre de 4 semaines. En plus :
   - aucune alarme n'est levée pendant les 8 premières semaines ;
   - la référence repart de zéro après chaque alarme.
6. **Dossiers de résultats.** Les variantes d'un agent ont leur propre dossier (`bandit~memory=True,...`), et l'on peut fixer un paramètre imbriqué d'un agent (`agent.params.adaptation.memory`).

7. **Empreinte du code.** Deux exécutions d'exp02 et 36 d'exp05 portent une empreinte différente des autres. Le code a changé pendant ces exécutions, mais seulement dans le numéro de version et dans le module des figures ; la simulation n'a pas été touchée. Sur votre machine, une exécution complète donnera une empreinte unique.

## Trois points à trancher avec le promoteur

1. **Calibrer les mécanismes d'adaptation.**
   - Faut-il adopter par défaut l'oubli déclenché par l'alarme, plutôt qu'une mémoire courte permanente ?
   - Faut-il réserver les contrôles aléatoires à la mesure (le vert d'office, l'estimation de la fraude cachée) plutôt qu'à l'apprentissage ?
2. **PPO.** Le garder comme résultat négatif documenté, ou lui donner un démarrage par imitation de la règle de canal (v2.1) ?
3. **Formulation v2.5.** Y faire entrer la règle duale des prix et la limite du PSI face à une fraude qui se déplace sans changer la composition du flux.

## Commandes

```
pytest
python scripts/run.py --experiment configs/experiments/exp02_v2_agents.yaml --workers 4
python scripts/run.py --experiment configs/experiments/exp03_v2_ablation.yaml --workers 4
python scripts/run.py --experiment configs/experiments/exp04_v2_prices.yaml --workers 4
python scripts/run.py --experiment configs/experiments/exp05_v2_alarm_memory.yaml --workers 4
python scripts/figures.py results/exp02_v2_agents      # idem pour exp03, exp04, exp05
```

## Étape suivante (v3)

L'adversaire à quatre voies d'évitement. Avec η = 0, la v3 doit reproduire la v2.
