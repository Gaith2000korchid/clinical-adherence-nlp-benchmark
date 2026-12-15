# Guide d'annotation : événements médicamenteux et observance (schéma 2.1)

Ce guide définit le schéma utilisé par le corpus synthétique
(`data/raw/synthetic_samples_schema2.1_gen2.1.1.json`, généré par
`scripts/generate_synthetic_data.py`, version 2.1.1 du générateur),
vérifié par `scripts/validate_corpus.py`, et attendu en sortie des trois extracteurs
(règles, spaCy, LLM). Les changements par rapport au schéma 2.0 sont listés en
[section 11](#11-historique-des-versions).

> **Avertissement.** Le corpus est **entièrement synthétique**. Il est produit par
> gabarits et ne contient aucune donnée clinique réelle. Les performances mesurées sur ce
> corpus ne mesurent que la cohérence avec les gabarits ; elles ne prouvent pas la
> généralisation à des comptes-rendus réels.

## 1. Unité annotée

Une annotation correspond à **un événement médicamenteux concernant un médicament
nommé** dans le texte. Une phrase peut contenir plusieurs événements, par exemple deux
médicaments ou un arrêt suivi d'un relais. Chaque événement est annoté séparément.

Format d'une annotation :

```json
{
  "type": "Prise",
  "medication": "ramipril",
  "dose": "5 mg",
  "quantity": "2 cp",
  "frequency": null,
  "date": "hier",
  "since": null,
  "adherence": null,
  "regimen_basis": "reported_actual",
  "negated": false,
  "evidence": {"start": 57, "end": 88, "text": "A pris 2 cp de ramipril 5 mg hier."},
  "medication_span": {"start": 72, "end": 80}
}
```

Champs par type (tous présents, `null` si l'information est absente du texte) :

| Type | Attributs |
| --- | --- |
| Prescription | `dose`, `quantity`, `frequency`, `duration` |
| Prise | `dose`, `quantity`, `frequency`, `date`, `since`, `adherence`, `regimen_basis` |
| Interruption | `date`, `reason`, `initiative` |

Champs communs à tous les types : `type`, `medication`, `negated`, `evidence` et
`medication_span`. Aucun autre champ n'est autorisé ; le champ `posology` du schéma v1
est supprimé (il mélangeait dose et fréquence).

## 2. Types d'événements

### 2.1 Prescription

Une décision de prescrire, d'introduire ou d'instaurer un traitement, prise dans le
document ou rapportée comme réalisée.

Exemples de déclencheurs : *prescription, Rx, mise sous, introduction, instauration, je
prescris, ordonnance remise, on débute, relais par*.

- « Mise sous metformine 850 mg 2x/j. » → Prescription (dose = `850 mg`, frequency = `2x/j`).
- « Arrêt du ramipril hier pour toux sèche, relais par amlodipine 5 mg le soir. » → une
  Interruption (ramipril) **et** une Prescription (amlodipine).

### 2.2 Prise

Un traitement que le patient prend, a pris, ou ne prend pas, selon le texte. Ce type
couvre trois situations à distinguer (voir section 6) :

1. le traitement habituel ou en cours : « Traitement habituel : … », « sous X », « prend X » ;
2. la prise effective et ponctuelle : « A pris 2 cp de X hier », « Dernière prise de X ce matin » ;
3. la non-prise, annotée avec `negated = true` : « ne prend pas son traitement par X »,
   « a oublié sa prise de X », « refuse de prendre le X prescrit ».

### 2.3 Interruption

Un arrêt, une suspension, une interruption ou une fenêtre thérapeutique d'un traitement.
Exemples de déclencheurs : *arrêt, stop, interrompu, suspension, interruption, fenêtre
thérapeutique, nous arrêtons*.

## 3. Négation

`negated = true` lorsque le texte **affirme que l'événement n'a pas eu lieu** :

- « Pas de prescription d'apixaban ce jour. » → Prescription, `negated = true` ;
- « N'a jamais pris le ramipril 5 mg malgré l'ordonnance. » → Prise, `negated = true` ;
- « A oublié sa prise de ramipril hier. » → Prise, `negated = true` ;
- « Poursuite du bisoprolol sans interruption. » → Interruption, `negated = true`.

**Portée.** La négation ne porte que sur la proposition qui contient le déclencheur. Dans
« Pas d'arrêt du Kardégic malgré épistaxis, mise sous oméprazole 20 mg », la Prescription
d'oméprazole n'est **pas** niée.

**Valeur inconnue.** Côté prédiction, `negated = null` signifie que le système ne s'est pas
prononcé. À l'évaluation, `null` est **différent** de `false` (voir section 9). Les
annotations de référence utilisent toujours `true` ou `false`.

Une négation n'implique pas l'absence de tous les attributs : les attributs explicitement
cités sont conservés (la dose dans « N'a jamais pris le ramipril 5 mg »), **sauf** le
motif et l'initiative d'une Interruption niée (section 7).

## 4. Temporalité

Quatre notions, dans quatre champs différents :

| Notion | Champ | Exemples |
| --- | --- | --- |
| Fréquence (rythme posologique) | `frequency` | `2x/j`, `matin et soir`, `si douleur`, `le soir` |
| Durée prescrite | `duration` | `pendant 7 jours`, `x 10j`, `au long cours` |
| Ancienneté d'une prise en cours | `since` | `depuis 2 ans`, `depuis sa sortie d'hospitalisation` |
| Date ponctuelle | `date` | `hier`, `ce matin`, `le 12/03`, `il y a 3 jours` |

Dans « A pris 2 cp de ramipril 5 mg hier. », on annote `quantity = "2 cp"`,
`dose = "5 mg"`, `date = "hier"` et `frequency = null`. « hier » ou « ce matin » désigne
**quand** la prise a eu lieu, et non un rythme.

Cas limite : « depuis 48h » dans une Interruption désigne la date de l'arrêt. On l'annote
dans `date`. Le champ `since` est réservé aux Prises.

## 5. Événements hypothétiques, propositions et refus

Ne sont **pas annotés** :

- les événements envisagés, conditionnels ou à discuter : « Discuter l'introduction du
  tramadol si persistance des symptômes. », « Un relais par apixaban pourra être envisagé
  en cas de récidive. » ;
- un traitement **seulement proposé puis refusé** : « Un traitement par apixaban a été
  proposé, refusé par le patient. », « Introduction du tramadol proposée, refusée par la
  patiente. ». Aucune prescription n'a été réalisée ; on n'en déduit pas une.

Les refus explicites sont annotés selon leur auteur :

| Situation | Annotation |
| --- | --- |
| Le médecin refuse de prescrire : « Il n'a pas été jugé utile de prescrire X », « Pas d'indication à introduire X » | Prescription, `negated = true` |
| Le patient refuse de prendre un médicament prescrit : « La patiente refuse de prendre le X prescrit. » | Prise, `negated = true`, `adherence = null` (aucune période documentée, section 6) |
| Traitement proposé et refusé, sans prescription établie | aucune annotation |

Ces phrases distractrices (hypothèses : environ 15 % des documents ; propositions refusées :
environ 7 %) produisent des faux positifs chez un système qui les extrait.

## 6. Traitement habituel, prise effective et observance démontrée

`adherence` ∈ {`bonne`, `partielle`, `nulle`, `null`}. Ce champ n'est renseigné que si le
texte **énonce** l'observance. Mentionner un traitement ne prouve pas qu'il soit bien pris.

**Non-prise ≠ non-observance.** Une Prise niée ne vaut **pas** automatiquement `nulle`.
`nulle` exige qu'une **absence complète de prise d'un traitement attendu** soit
**explicitement documentée sur la période considérée** (« jamais », « depuis … »). Une
omission ponctuelle, une interruption médicalement décidée, une absence de prise sans
prescription établie ou un refus sans période documentée gardent `adherence = null`.

| Formulation | adherence |
| --- | --- |
| « Traitement habituel : X 5 mg 1x/j » | `null` |
| « Pt sous X depuis 2 ans » | `null` |
| « Reçoit X …, bonne tolérance » | `null` (la tolérance n'est pas l'observance) |
| « A pris 2 cp de X hier » | `null` (prise ponctuelle) |
| « Prend bien son traitement par X » | `bonne` |
| « Prise régulière de X », « Observance correcte : X » | `bonne` |
| « Oublis fréquents de X », « de façon irrégulière » | `partielle` |
| « N'a jamais pris le X malgré l'ordonnance » | `nulle` (traitement attendu, jamais pris) |
| « Ne prend pas son traitement par X depuis 2 ans » | `nulle` (traitement attendu, période documentée) |
| « A oublié sa prise de X hier » | `null` (omission ponctuelle), `negated = true` |
| « Dit ne plus prendre le X le matin » | `null` (pas de prescription établie ni de période), `negated = true` |
| « Refuse de prendre le X prescrit » | `null` (aucune période documentée), `negated = true` — validé |

### 6.1 `regimen_basis` (Prise)

`regimen_basis` ∈ {`prescribed`, `reported_actual`, `null`} indique sur quoi porte la dose,
la fréquence ou la quantité annotée :

- `prescribed` : la posologie citée est explicitement la posologie prescrite ou théorique
  (« 850 mg 2x/j **en théorie** », « N'a jamais pris le X 5 mg **malgré l'ordonnance** ») ;
- `reported_actual` : la phrase rapporte ce que le patient prend ou a réellement pris
  (« Le patient **prend** X 5 mg 1x/j », « **A pris** 2 cp de X 5 mg hier », « **Dernière
  prise** de X 5 mg ce matin », « **Prend bien** … », « **Prise régulière** de … ») ;
- `null` : aucune dose / fréquence / quantité, ou base indéterminée (« Traitement
  habituel : … », « sous X … », « reçoit X … », « Observance correcte : X … »).

`regimen_basis` est **réservé aux événements Prise** : une Prescription décrit par
définition une posologie prescrite.

Dans les phrases d'oubli, les valeurs explicitement prescrites sont conservées dans `dose`
et `frequency` et marquées `regimen_basis = prescribed`.

**Prise irrégulière.** L'irrégularité n'impose pas `null` à elle seule :

- si la dose **effectivement prise** lors d'une prise rapportée est explicite (« A pris
  2 cp de X 5 mg hier, prises irrégulières par ailleurs »), `reported_actual` ;
- si la phrase mêle une posologie habituelle et une prise irrégulière sans distinguer
  ce qui est prescrit de ce qui est réellement pris (« Prend X 5 mg 2x/j de façon
  irrégulière » : 2x/j n'est ni sûrement la posologie prescrite, ni la fréquence réelle),
  `null`. Cette ambiguïté est assumée ; le schéma n'est pas complexifié pour la lever.

Le corpus synthétique actuel ne contient que le second cas (gabarit « de façon
irrégulière ») ; le premier n'est couvert que par les tests de régression.

`regimen_basis` **n'entre dans aucun des quatre modes d'évaluation**. Il est mesuré à part
(`attribute_agreement` et `regimen_basis_analysis`, section 9).

## 7. Initiative d'une interruption

`initiative` ∈ {`patient`, `médecin`, `null`}. Ce champ n'est renseigné que si le texte
**identifie explicitement le décideur** :

- `patient` : décision personnelle explicite — « A arrêté de lui-même X », « à l'initiative
  du patient », motif « décision du patient », ou refus **attribué au patient** qui motive
  l'arrêt (« pour refus des injections par le patient ») ;
- `médecin` : décision médicale explicite — « Nous arrêtons X ce jour », « stoppé par le
  cardiologue », « sur avis médical » ;
- `null` dans tous les autres cas, notamment :
  - « Arrêt du X hier pour hyperkaliémie » (décision médicale plausible, non énoncée) ;
  - « Fenêtre thérapeutique du X » (décideur non identifiable dans le texte) ;
  - « Le patient a interrompu le X » (le patient est l'agent de l'arrêt, pas forcément
    son décideur) ;
  - motifs « oubli », « coût du traitement », « voyage », « rupture de stock » ;
  - « pour refus des injections » sans attribution explicite du refus au patient
    (arbitrage validé).

**Interruption niée** (« Pas d'arrêt du X malgré les nausées. ») : toujours
`initiative = null` **et** `reason = null`. Les nausées sont un contexte clinique, pas le
motif d'une interruption effective.

## 8. Valeurs inconnues, `evidence` et `medication_span`

- Une information absente du texte vaut `null`. On ne complète jamais avec une valeur
  habituelle ou une connaissance pharmacologique.
- Tout attribut textuel (`dose`, `quantity`, `frequency`, `duration`, `date`, `since`,
  `reason`) est une **sous-chaîne** de la phrase d'évidence (casse ignorée). Les champs
  catégoriels (`adherence`, `initiative`, `regimen_basis`) prennent des valeurs contrôlées.
- `quantity` (nombre d'unités : `2 cp`, `1 comprimé`) est distincte de `dose` (dosage
  unitaire : `5 mg`, `20 UI`).
- `evidence` contient les positions `[start, end)` de la phrase source et son texte ;
  `medication_span` les positions de la mention du médicament.
- Le nom du médicament est conservé tel qu'il est écrit (`Kardégic`, `insuline glargine`).
  L'évaluation le normalise (minuscules, espaces).

Ces règles sont vérifiées par `adherence_extraction.corpus.validate_corpus` (et
`scripts/validate_corpus.py`) pour tout corpus évalué, généré ou externe.

## 9. Conventions d'évaluation (`src/adherence_extraction/evaluation.py`)

| Mode | Clé d'appariement |
| --- | --- |
| `relaxed` | type + médicament normalisé |
| `polarity` | + `negated` |
| `strict` | + `dose` + `frequency` pour Prescription et Prise |
| `extended` | strict + `duration` (Prescription) ; `quantity`, `date`, `since`, `adherence` (Prise) ; `date`, `reason`, `initiative` (Interruption) |

**Limitations assumées de la version 2.1** : la `quantity` des Prescriptions est annotée
mais **n'est pas évaluée** en mode `extended` ; `regimen_basis` est hors des quatre modes.

Règles de calcul :

- **Appariement un à un, par document, indépendant de l'ordre.** Pour chaque document, le
  nombre de TP est l'intersection des multiensembles de clés prédites et de référence. Un
  doublon prédit en surnombre compte comme FP ; un doublon de référence non retrouvé, comme FN.
- **Normalisation des valeurs** avant comparaison : minuscules ; apostrophes unifiées ;
  virgule décimale → point ; espace supprimé entre un nombre et son unité (`5 mg` = `5mg`) ;
  espaces fusionnés ; ponctuation de bord retirée. Aucune autre équivalence :
  `2x/j` ≠ `2 fois par jour`.
- **`null` ≠ `false`** pour `negated`, et `null` ≠ valeur pour tout attribut.
- **Micro** : P/R/F1 sur les TP/FP/FN cumulés de tous les types.
- **Macro** : moyenne non pondérée par type, **en excluant les classes absentes à la fois
  des prédictions et des références** (tp + fp + fn = 0), dont les métriques valent `null`.
- **Division par zéro** : précision sans prédiction ou rappel sans référence valent 0, dès
  lors que la classe est présente de l'autre côté.
- **Support** : nombre d'annotations de référence par type.
- **Appariement des attributs hors modes** (évaluateur 1.1.0, `match_attribute_pairs`).
  Dans chaque document, les événements de même clé relaxed (type + médicament) sont appariés
  un à un, min(n_réf, n_préd) paires par clé, **indépendamment de l'ordre des listes** :
  1. coût d'une paire, comparé dans l'ordre (lexicographique) : recouvrement des positions
     d'`evidence` (à défaut, égalité du texte d'`evidence` normalisé), puis distance entre
     `medication_span`, puis nombre de désaccords sur les attributs du mode extended (dont
     `negated`) ;
  2. positions absentes : rang neutre, meilleur qu'une non-correspondance avérée
     (positions disjointes, textes différents), moins bon qu'une correspondance ;
  3. choix glouton des paires par coût croissant ; égalités départagées par une clé
     canonique (positions, texte d'`evidence`, autres champs) indépendante de l'ordre ;
  4. **la valeur de l'attribut évalué (`regimen_basis`) n'intervient jamais** dans le coût
     ni dans le départage ;
  5. **ambiguïté irréductible, décidée au niveau du groupe** : à chaque niveau de coût, les
     paires encore disponibles de ce coût forment des composantes connexes (références et
     prédictions reliées par une paire de même coût), à l'intérieur desquelles le choix est
     arbitraire. Une composante n'est décisive que si toutes ses références ont la même
     valeur de l'attribut et toutes ses prédictions la même valeur (par exemple des
     doublons exacts) : le résultat ne dépend alors d'aucun choix. Sinon, **toutes** les
     paires retenues dans la composante comptent comme appariées mais sont **exclues** de
     l'évaluation de l'attribut et comptées à part (`n_ambiguous`). Les événements de la
     composante restés libres sont marqués : toute paire formée plus tard avec eux est
     aussi ambiguë, pour qu'un choix arbitraire antérieur ne rende pas une paire ultérieure
     artificiellement certaine. La règle est conservatrice : une composante non uniforme
     est exclue même dans les rares cas où toutes ses affectations donneraient le même
     résultat (deux références de valeurs différentes et deux prédictions identiques, par
     exemple).

  L'évaluateur 1.0.0 appariait dans l'ordre d'apparition des prédictions : son résultat en
  dépendait. Les métriques des quatre modes n'utilisent pas cet appariement.
- **Accord hors métriques** (`attribute_agreement`) : part des paires non ambiguës dont
  l'attribut (après normalisation) est identique.
- **Analyse indépendante de `regimen_basis`** (`regimen_basis_analysis`,
  `scripts/analyze_regimen_basis.py`) : distribution des classes de référence (toutes les
  Prises), nombre de références appariées en relaxed et non appariées, matrice de
  confusion, P/R/F1 par classe (`null` est une classe), macro-F1 (même convention
  d'exclusion que ci-dessus), accuracy, et **baseline constante prédisant `null`** calculée
  sur la même population. Comme chaque extracteur n'est comparable que sur ses propres
  paires, l'analyse est refaite sur la **population commune** : les références appariées
  par tous les extracteurs.

## 10. Cas ambigus

| Phrase | Décision | Justification |
| --- | --- | --- |
| « Arrêt du Kardégic hier pour intervention chirurgicale programmée. » | initiative `null` | contexte médical probable mais non énoncé |
| « Fenêtre thérapeutique du X le 12/03 pour inefficacité. » | initiative `null` | décideur non identifiable (arbitrage 2.1) |
| « Arrêt du X hier pour décision du patient. » | initiative `patient` | le motif énonce la décision personnelle |
| « Le patient a interrompu le X hier (toux sèche). » | initiative `null` | agent ≠ décideur (arbitrage 2.1) |
| « Arrêt de l'insuline glargine hier pour refus des injections. » | initiative `null` | le refus n'est pas explicitement attribué au patient |
| « … pour refus des injections par le patient. » | initiative `patient` | refus du patient explicite, motif de l'arrêt |
| « Arrêt du X hier pour oubli. » | initiative `null` | un oubli n'est pas une décision |
| « Pas d'arrêt du X malgré nausées. » | Interruption niée, reason `null`, initiative `null` | contexte clinique, pas motif d'un arrêt réalisé |
| « Arrêt du X …, puis introduction du X 10 mg » | une Interruption + une Prescription | reprise du même médicament |
| « Reçoit X 5 mg 1x/j, bonne tolérance. » | Prise, adherence `null` | tolérance ≠ observance |
| « Oublis fréquents de X …, 850 mg 2x/j en théorie. » | dose/frequency annotées, `regimen_basis = prescribed` | posologie prescrite, pas réellement prise |
| « Le patient dit ne plus prendre le X le matin. » | Prise niée, adherence `null`, frequency `le matin` | non-prise sans prescription établie |
| « La patiente refuse de prendre la X prescrite. » | Prise niée, adherence `null` | refus documenté sans période (validé) |
| « A oublié sa prise de X hier soir. » | Prise niée, adherence `null` | omission ponctuelle (validé) |
| « Un traitement par X a été proposé, refusé par le patient. » | non annoté | aucune prescription effective établie (validé) |
| « Prend X 5 mg 2x/j de façon irrégulière. » | adherence `partielle`, `regimen_basis = null` | posologie habituelle et prise irrégulière mêlées |
| « A pris 2 cp de X 5 mg hier, prises irrégulières par ailleurs. » | `regimen_basis = reported_actual` | dose d'une prise effective explicitement rapportée |

Ces décisions ont été validées pour la clôture de la phase 1. Elles restent à
confirmer par un relecteur clinique avant toute annotation de données réelles.

## 11. Historique des versions

### Générateur 2.1.1 (2026-12-15) — corrections linguistiques, schéma 2.1 inchangé

Accord des articles au genre des médicaments (« la metformine », « de la sertraline »),
élision « d'elle-même », accord « prescrite », pluriel « 2 sachets », article de
l'indication « des douleurs lombaires ». Mêmes tirages aléatoires qu'en 2.1.0 : à graine
égale, les documents se correspondent un à un. Seule annotation modifiée : la `quantity`
« N sachet » devient « N sachets ». Ces corrections visent la qualité linguistique, pas les
performances. Le corpus, le code et les résultats du générateur 2.1.0 sont archivés dans
`results/schema_2.1/`.

Précisions d'arbitrage validées à la même date (sans changement d'annotation dans le
corpus) : `regimen_basis` réservé aux Prises et règle de la prise irrégulière (§6.1) ;
« pour refus des injections » → initiative `null` ; refus sans période → adherence `null` ;
oubli ponctuel → Prise niée ; proposition refusée → non annotée.

### 2.1 (2026-12-15) — arbitrages après revue scientifique

| # | Changement | Effet sur les annotations |
| --- | --- | --- |
| 1 | Fenêtre thérapeutique : plus d'initiative `médecin` automatique | `initiative = null` sauf décideur explicite |
| 2 | Non-prise ≠ non-observance | `nulle` seulement si absence complète d'un traitement attendu documentée sur une période ; « dit ne plus prendre » → `null` ; nouveaux gabarits « a oublié sa prise » et « refuse de prendre … prescrit » (Prise niée, `null`) |
| 3 | Initiative du patient : décision personnelle explicite seulement | « a interrompu » → `null` ; « refus des injections » → `null` ; nouveau motif « refus des injections par le patient » → `patient` |
| 4 | Interruption niée | `reason = null` en plus de `initiative = null` |
| 5 | Nouvel attribut `regimen_basis` (Prise) | `prescribed` / `reported_actual` / `null`, hors des quatre métriques |
| 6 | Refus : médecin → Prescription niée ; patient → Prise niée ; proposé puis refusé → non annoté | nouveaux distracteurs « proposé, refusé par … » |
| 7 | Quantité des prescriptions : annotée, hors mode `extended` (limitation documentée) | aucun |
| — | Validation systématique des corpus (`validate_corpus`) ; corpus 2.0 et v1 refusés | — |

Les nouveaux gabarits modifient le tirage aléatoire : à graine égale, **les documents 2.1
diffèrent des documents 2.0**. Les résultats, le corpus et le code 2.0 sont archivés dans
`results/schema_2.0/`.

### 2.0 (2026-12-14)

Refonte du schéma v1 : attributs ancrés dans le texte, `null` pour l'inconnu, quantité /
dose / date / fréquence distinctes, suppression de `posology`, plus d'observance `bonne` ni
d'initiative `médecin` par défaut, distracteurs hypothétiques.
