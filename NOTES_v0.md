# Note de version v0 (crtsim 0.1.0)

## Ce que contient la v0

Le socle prévu par la spécification : le monde synthétique avec fraude
exogène (scénarios S0 à S4), les profils fixes, le budget hebdomadaire,
l'environnement, l'oracle, le regret dynamique, le temps de récupération,
la couverture, le journal des décisions, l'exécuteur et les grilles
d'expériences. Deux agents de contrôle seulement : l'agent aléatoire et
l'agent informé. Aucun agent n'apprend encore ; c'est l'objet de la v1.

## Tests

33 tests passent (Python 3.11, versions de `environment.yml`) :

- l'oracle donne la même valeur qu'un programme linéaire (300 instances) ;
- le budget n'est jamais dépassé, et le niveau 0 signifie toujours un budget épuisé ;
- une déclaration libérée ne révèle jamais sa fraude ;
- le budget de variation d'un cas construit à la main est exact ;
- deux agents avec la même graine voient les mêmes déclarations et la même fraude ;
- la même configuration produit les mêmes fichiers ;
- l'interface Gymnasium et l'interface hebdomadaire donnent la même trajectoire ;
- aucun module d'agent n'importe le monde (le test échoue bien si l'on en ajoute un) ;
- tests de cohérence : agent aléatoire en regret linéaire, agent informé
  proche de l'oracle, regret nul en moyenne quand le budget ne contraint pas,
  récupération immédiate de l'agent informé.

## Premiers résultats (exp00_v0_checks)

5 scénarios × 2 agents × 3 budgets × 20 graines, 104 semaines de 1 000
déclarations. Regret en pourcentage du rendement de l'oracle :

| | Aléatoire | Informé |
|---|---|---|
| β = 0,01 | 86–87 % | 3,4–3,5 % |
| β = 0,05 | 85–86 % | 3,6–3,8 % |
| β = 0,10 | 84–85 % | 3,1–3,2 % |

Budget de variation moyen : S0 = 0 ; S1 = 0,14 ; S3 = 0,23 ; S4 = 0,43 ;
S2 = 0,82. L'ordre des scénarios par intensité de changement est celui
attendu.

L'agent aléatoire perd la même part dans tous les scénarios : son choix ne
dépend pas de l'endroit où se trouve la fraude, donc une rupture ne le gêne
pas. Les agents qui apprennent (v1) n'auront pas cette propriété, et c'est ce
que les scénarios S1 à S4 doivent faire apparaître.

## Écarts à la spécification

1. **Équation (S2) remplacée.** La règle prévue mélangeait la répartition de
   la fraude avec une copie permutée. Après sept ruptures en S2, la part
   maximale d'un profil tombait de 0,46 à 0,14, presque l'uniforme (0,125).
   La fraude s'aplatissait et le ciblage perdait son objet : S2 mesurait
   l'homogénéisation, pas l'adaptation. Une rupture échange maintenant les
   parts de fraude d'un sous-ensemble de max(2, round(δC)) profils, sans
   qu'aucun ne garde la sienne. La concentration de la fraude reste la même ;
   seul son emplacement change. Un test le vérifie.
2. **`ProfileModel.assign` reçoit le lot de la semaine** (et non seulement
   les attributs x). Les profils fixes lisent le type latent ; les profils
   appris (v4) liront les attributs.
3. **Fichier `world/world.py` ajouté** : une façade qui assemble processus de
   fraude, générateur et résultats. Elle seule détient la vérité.
4. **Agent informé** : il suit les taux de l'oracle avec un compteur
   déterministe plutôt qu'un tirage au sort, ce qui réduit sa variance.
   **Agent à table fixe** ajouté : il sert aux tests et servira à rejouer
   les règles extraites en v4.
5. **Capacité de l'oracle** : K_w / N_w (capacité effective) au lieu de β.
   Les deux coïncident dès que βN est entier, ce qui est le cas par défaut.
6. **Empreinte du code** dans `meta.json`. Une exécution n'est réutilisée que
   si la configuration et le code sont identiques. Sans cela, un résultat
   produit par une ancienne version du code aurait pu être repris en silence.
7. **Grilles et une première figure** avancées de la v1 à la v0, pour les
   contrôles.
8. **Canaux** rangés par risque décroissant : rouge, jaune, bleu, vert.

## Deux constats à discuter avec le promoteur

**La tolérance de 1 % était irréaliste.** Même l'agent informé, qui connaît
la vraie fraude, perd 3 à 4 % du rendement de l'oracle. Il décide déclaration
par déclaration sans savoir combien il en reste dans la semaine : l'état
(c, b) ne contient pas d'horloge. Deux options : ajouter la progression dans
la semaine à l'état (l'espace d'états grossit), ou garder l'état et comparer
les agents à la fois à l'oracle et à l'agent informé. Le test retient une
tolérance de 8 %.

**La politique optimale ne voit presque rien.** L'oracle et l'agent informé
n'inspectent qu'un ou deux profils sur huit (couverture de 12 à 19 %). Un
agent qui imiterait parfaitement l'oracle ne verrait pas une rupture sur
les autres profils. C'est le problème des étiquettes sélectives sous sa
forme la plus nette, et c'est l'argument pour une exploration délibérée dans
les agents de la v1.

## Commandes

```
pytest
python scripts/run.py --experiment configs/experiments/exp00_v0_checks.yaml --workers 4
python scripts/figures.py results/exp00_v0_checks
```

## Étape suivante (v1)

Règle de canal, ε-glouton, UCB et Thompson à fenêtre glissante adaptés au
budget, puis l'expérience de référence S0–S4 × 3 budgets.
