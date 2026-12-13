# Note de version v1 (crtsim 1.1.0)

## Ce que contient la v1

La v1 met en œuvre la Spécification v2.0 jusqu'aux politiques de référence.

- **Règles DGDA.** Il y a trois régimes par groupe SH : vert d'office, rouge d'office et discrétionnaire. Le statut de fugitif présumé l'emporte sur le vert d'office.
- **Quatre circuits SYDONIA.** V (vert), B (bleu, contrôle a posteriori), J (jaune, contrôle documentaire) et R (rouge, contrôle documentaire et visite).
- **Trois capacités hebdomadaires** : documentaire, visite et contrôle a posteriori. Les rouges d'office les consomment en premier. Une réserve est gardée pour les fugitifs présumés jusqu'aux trois quarts de la semaine.
- **Opérateurs.** Les importateurs sont réguliers, occasionnels ou fugitifs. Il y a 40 commissionnaires en douane, chacun avec une propension à la complicité tirée d'une loi Bêta. La fraude a deux origines possibles : la complicité, ou l'importateur seul, à l'insu du commissionnaire.
- **Registre des opérateurs.** Il ne contient que ce que la douane sait : les déclarations déposées et les résultats déjà révélés. Il donne les classes E (importateur) et Z (commissionnaire).
- **Résultats différés.** Les résultats J et R sont connus en fin de semaine, ceux de B après `pca_delay_weeks` semaines (26 par défaut). L'agent ne reçoit jamais le résultat d'une déclaration libérée en V.
- **Oracle** : un programme linéaire hebdomadaire sur les trois capacités, éq. (18).
- **Politiques de référence** :
  - la règle de canal reconstruite (arbre de décision appris sur le canal SYDONIA simulé) ;
  - XGBoost, réentraîné chaque semaine sur les résultats révélés ;
  - l'agent aléatoire ;
  - l'agent informé (plancher, réservé aux tests) ;
  - une règle fixe par profil (tests, et rejeu des règles extraites en v4).
- **Traçabilité.** Chaque paramètre porte une étiquette de source, écrite dans `sources.csv` à chaque exécution.

Les agents qui apprennent (bandit contextuel, DQN, PPO sous contrainte) et les mécanismes d'adaptation viennent en v2.

## Tests

56 tests passent sous Python 3.11 (versions de `environment.yml`) et sous Python 3.13 (versions récentes des bibliothèques). Ils vérifient les points suivants.

- **Routage.**
  - Un rouge d'office ne va qu'en R.
  - Un vert d'office ordinaire ne va qu'en V ou B.
  - Un fugitif présumé a accès aux quatre circuits.
- **Capacités.**
  - Les rouges d'office sont servis d'abord, et le débordement est compté.
  - La réserve n'est ouverte qu'aux fugitifs présumés avant sa libération.
  - Les capacités ne sont jamais dépassées.
- **Registre.** Les classes E et Z sont vérifiées sur un cas construit à la main.
- **Résultats différés.**
  - Les résultats B reviennent exactement δ_B semaines plus tard.
  - Aucun résultat n'arrive avant son échéance.
  - L'observation ne contient aucun champ de vérité.
- **Fugitifs.** Ψ = 0 : aucun recouvrement a posteriori sur un fugitif, même quand la fraude est détectée.
- **Nombres aléatoires communs.** Un circuit plus sensible détecte toute fraude qu'un circuit moins sensible détecte.
- **Oracle.**
  - Il donne la même valeur que l'énumération exhaustive (150 petites instances).
  - Sa solution est entière.
- **Temps de récupération (v1.1).** Il est vérifié à la main sur des trajectoires construites : rupture brusque, agent que la rupture ne touche pas, censure jusqu'à la rupture suivante, dérive comptée depuis sa fin, et changement qui s'achève avec l'horizon.
- **Reproductibilité.** Même configuration, mêmes fichiers. Mêmes déclarations pour tous les agents.
- **Gymnasium.** L'interface Gymnasium et l'interface hebdomadaire donnent la même trajectoire.
- **Architecture.** Les agents n'importent que `interfaces`. Le registre n'importe pas le monde.
- **Configuration.** Les étiquettes de source appartiennent à la liste autorisée.
- **Cohérence.**
  - L'agent informé est à moins de 1 % de l'oracle.
  - L'agent aléatoire a un regret linéaire.
  - XGBoost fait mieux que l'aléatoire.
  - L'agent informé récupère immédiatement après une rupture.

Les tests de l'estimateur IPW et de l'alarme PSI relèvent de la v2.

## Premiers résultats (exp01_v1_checks)

Le plan : 5 scénarios × 4 agents × 10 graines (100 à 109), soit 200 exécutions de 104 semaines de 1 000 déclarations. Elles ont pris 17 minutes sur 2 cœurs.

Regret en pourcentage du rendement de l'oracle (moyenne sur les graines, ± demi-largeur de l'intervalle à 95 %) :

| Scénario | ΔT | Aléatoire | Règle de canal | XGBoost | Informé |
|---|---|---|---|---|---|
| S0 | 0 | 102,9 ± 2,5 | 70,2 ± 7,9 | 45,2 ± 4,5 | 0,01 |
| S1 | 0,18 | 101,6 ± 2,3 | 82,1 ± 5,0 | 57,0 ± 4,7 | 0,01 |
| S3 | 0,25 | 101,2 ± 2,1 | 84,9 ± 5,3 | 57,4 ± 5,3 | 0,01 |
| S4 | 0,55 | 101,8 ± 2,2 | 82,1 ± 4,9 | 54,4 ± 4,2 | 0,01 |
| S2 | 0,92 | 102,0 ± 1,4 | 91,0 ± 6,5 | 62,0 ± 4,0 | 0,02 |

**Ordre des agents.** Il est le même dans tous les scénarios : informé, XGBoost, règle de canal, aléatoire.

**Effet des ruptures.**
- Les deux politiques de référence perdent du terrain dès qu'il y a des ruptures.
- La règle de canal passe de 70 % de regret en S0 à 91 % en S2.
- XGBoost passe de 45 % à 62 %.
- L'agent aléatoire n'en souffre pas, comme en v0.

**Agent aléatoire.** Son regret dépasse 100 % : en moyenne, il contrôle des déclarations qui coûtent plus qu'elles ne rapportent.

**Indicateurs opérationnels**, scénario S0 (figure `operational_*.png`) :

| | Aléatoire | Règle de canal | XGBoost | Informé |
|---|---|---|---|---|
| Taux de résultats positifs des contrôles | 2,0 % | 13,7 % | 8,4 % | 9,7 % |
| Valeur de fraude restée en vert | 15,3 % | 15,5 % | 12,7 % | 11,0 % |
| Fraude des fugitifs recouvrée | 7 % | 22 % | 33 % | 61 % |
| Délai de libération ajouté (jours) | 0,23 | 0,16 | 0,21 | 0,24 |
| Importateurs contrôlés sur 13 semaines | 44 % | 33 % | 45 % | 49 % |

**Les fugitifs.** Chaque semaine, environ 42 déclarations viennent d'importateurs présumés fugitifs. Environ 19 viennent de vrais fugitifs, dont 13 sont repérés par le registre. La règle de présomption retrouve donc à peu près 70 % des fugitifs, mais deux présumés sur trois n'en sont pas.

## Écarts à la spécification v2.0

1. **Capacités par défaut.**
   - La v1 utilise 12 % (documentaire), 6 % (visite) et 1 % (a posteriori) du flux. La spécification prévoyait 10 %, 5 % et 1 %.
   - Raison : les rouges d'office (environ 3,5 % du flux) consomment d'abord la capacité de visite. Avec 5 %, il ne restait presque rien à l'agent pour R.
   - Ces valeurs restent des hypothèses à calibrer sur les données DGDA.
2. **Activité des fugitifs.** Elle vaut 1,0 au lieu de 0,5. Avec 0,5, les fugitifs ne déposaient que 0,7 % des déclarations, trop peu pour mesurer quoi que ce soit.
3. **L'oracle n'est pas contraint par la réserve des fugitifs.**
   - Le regret dû à la réserve fait l'objet d'une mesure séparée (expérience E5).
   - En pratique, la réserve n'a coûté de la valeur à l'agent informé que dans 8 semaines sur 5 200, au plus 0,17 % de l'oracle.
4. **Oracle clairvoyant sur le lot réalisé.**
   - Le programme linéaire est résolu sur les déclarations réelles de la semaine, avec leurs gains espérés vrais.
   - En espérance, il coïncide avec la forme en proportions de l'éq. (18).
5. **Solution entière.**
   - Les capacités sont emboîtées (la visite est incluse dans le documentaire), et la capacité a posteriori est séparée.
   - La matrice des contraintes est donc celle d'un réseau de flot, et le programme linéaire a une solution entière. Un test le vérifie.
   - L'agent informé peut donc jouer exactement la solution de l'oracle. Son écart à l'oracle tombe de 3 à 4 % en v0 à environ 0,01 %.
   - La conséquence : en v1, l'agent informé est un plancher clairvoyant sur la semaine, pas un agent en ligne.
6. **Canal SYDONIA simulé.**
   - Les parts configurées (rouge 5 %, jaune 8 %, bleu 1 %, vert 86 %) s'appliquent aux seules déclarations discrétionnaires.
   - Les rouges d'office sont rouges et les verts d'office sont verts, comme dans SYDONIA.
7. **Fichier `env/factory.py` ajouté.** Il assemble le monde et l'environnement, pour que l'environnement n'importe pas la couche des expériences.
8. **Répertoires de résultats** nommés `cap=<doc>-<vis>-<pca>` au lieu de `beta=<β>`.

## Temps de récupération relatif (formulation v2.4)

**Le problème.** Le critère de la v2.3 demandait que l'écart à l'oracle redescende sous ε = 10 % après une rupture. XGBoost et la règle de canal restent au-dessus de 40 % même sans rupture : toutes leurs récupérations étaient censurées, et la mesure ne distinguait pas les agents.

**La nouvelle définition, éq. (19a)–(19b).**
- L'agent est comparé à lui-même. Son niveau de référence est son écart relatif à l'oracle sur les 8 semaines qui précèdent la rupture (moins si la rupture précédente est plus proche).
- Il a récupéré quand son écart, moyenné sur 4 semaines, revient à moins de 5 points de ce niveau.
- Pour une dérive graduelle (S3), le compte commence à la fin de la dérive, pas à son début. Sinon la récupération serait immédiate et sans objet, puisque l'écart grandit peu à peu.
- Un changement qui s'achève avec l'horizon (la seconde dérive de S3, semaines 78 à 104) n'est pas mesurable. Il est écarté au lieu d'être compté comme censuré.
- `summary.json` donne, pour chaque rupture, le niveau de référence, le pic d'écart, ϑ_j, la censure et un signal quand la rupture précédente est elle-même censurée, car le niveau de référence est alors déjà dégradé.
- `scripts/figures.py` écrit `recovery_table.csv`.

**Résultats d'exp01** (10 graines ; ϑ moyen calculé sur les ruptures récupérées seulement) :

| Scénario | Agent | Ruptures | Censurées | ϑ moyen (sem.) | ϑ max | Écart avant → pic (points) |
|---|---|---|---|---|---|---|
| S1 | Règle de canal | 10 | 70 % | 0 | 0 | 72 → 100 |
| S1 | XGBoost | 10 | 40 % | 11,7 | 33 | 42 → 88 |
| S2 | Règle de canal | 70 | 24 % | 0,3 | 7 | 91 → 98 |
| S2 | XGBoost | 70 | 19 % | 1,1 | 9 | 59 → 71 |
| S3 | Règle de canal | 10 | 70 % | 0 | 0 | 72 → 99 |
| S3 | XGBoost | 10 | 30 % | 4,6 | 16 | 49 → 71 |
| S4 | Règle de canal | 30 | 47 % | 0,3 | 5 | 81 → 92 |
| S4 | XGBoost | 30 | 23 % | 2,5 | 17 | 49 → 65 |

L'agent informé récupère toujours à 0 semaine. L'agent aléatoire, que les ruptures ne touchent pas, récupère aussi à 0 dans presque tous les cas.

**Lecture.**
- La mesure distingue maintenant les agents.
- La règle de canal ne réapprend pas : après une rupture, soit elle n'a rien perdu (ϑ = 0), soit elle ne revient jamais (70 % de censure en S1 et S3).
- XGBoost perd davantage au moment de la rupture (+46 points en S1). Il est pourtant le seul à revenir à son niveau, en 12 semaines en moyenne en S1.
- C'est exactement le comportement que les mécanismes d'adaptation de la v2 doivent raccourcir.

**Une limite.**
- En S2 (ruptures toutes les 13 semaines), l'agent aléatoire est censuré 6 fois sur 70, alors que les ruptures ne le touchent pas. C'est l'effet du bruit hebdomadaire sur une fenêtre de recherche courte : environ 9 % de fausses censures.
- Les comparaisons d'agents en S2 doivent donc porter sur plusieurs graines, et non sur une rupture isolée.

## Un constat à discuter avec le promoteur

**Taux de résultats positifs et rendement ne racontent pas la même histoire.**
- La règle de canal a le meilleur taux de résultats positifs (13,7 %), meilleur même que l'agent informé, mais un regret de 70 %.
- Elle cible les déclarations les plus probablement frauduleuses, pas celles dont le recouvrement net des coûts est le plus élevé.
- Si la DGDA suit le taux de résultats positifs, une politique peut s'améliorer sur cet indicateur et perdre en recettes. L'article 2 doit montrer les deux.

## Commandes

```
pytest
python scripts/run.py --experiment configs/experiments/exp01_v1_checks.yaml --workers 4
python scripts/figures.py results/exp01_v1_checks
```

## Étape suivante (v2)

- Bandit contextuel, DQN et PPO sous contrainte (Stable-Baselines3) avec les prix de Lagrange.
- Mémoire courte γ, alarme PSI, exploration minimale ε avec estimateur IPW.
- Délai de détection, et ablation de ces mécanismes.
