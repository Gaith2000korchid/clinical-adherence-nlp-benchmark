# Guide d'annotation : événements médicamenteux et observance (schéma v2.0)

Ce guide définit le schéma utilisé par le corpus synthétique
(`data/raw/synthetic_samples_v2.json`, généré par `scripts/generate_synthetic_data.py`)
et attendu en sortie des trois extracteurs (règles, spaCy, LLM).

> **Avertissement.** Le corpus v2 est **entièrement synthétique**. Il est produit par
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
  "negated": false,
  "evidence": {"start": 57, "end": 88, "text": "A pris 2 cp de ramipril 5 mg hier."},
  "medication_span": {"start": 72, "end": 80}
}
```

Champs par type (tous présents, `null` si l'information est absente du texte) :

| Type         | Attributs                                                 |
|--------------|-----------------------------------------------------------|
| Prescription | `dose`, `quantity`, `frequency`, `duration`               |
| Prise        | `dose`, `quantity`, `frequency`, `date`, `since`, `adherence` |
| Interruption | `date`, `reason`, `initiative`                            |

Champs communs à tous les types : `type`, `medication`, `negated`, `evidence` et `medication_span`.

Le champ `posology` du schéma v1 est **supprimé** : il mélangeait dose et fréquence.

## 2. Types d'événements

### 2.1 Prescription

Il s'agit d'une décision de prescrire, d'introduire ou d'instaurer un traitement, prise
dans le document ou rapportée comme réalisée.

Exemples de déclencheurs : *prescription, Rx, mise sous, introduction, instauration, je
prescris, ordonnance remise, on débute, relais par*.

- « Mise sous metformine 850 mg 2x/j. » → Prescription (dose = `850 mg`, frequency = `2x/j`).
- « Arrêt du ramipril hier pour toux sèche, relais par amlodipine 5 mg le soir. » → une
  Interruption (ramipril) **et** une Prescription (amlodipine).

### 2.2 Prise

Il s'agit d'un traitement que le patient prend, qu'il ait pris ou qu'il ne prenne pas,
selon le texte. Ce type couvre trois situations qu'il faut distinguer (voir section 6) :

1. le traitement habituel ou en cours : « Traitement habituel : … », « sous X », « prend X » ;
2. la prise effective et ponctuelle : « A pris 2 cp de X hier », « Dernière prise de X ce matin » ;
3. la non-prise : « ne prend pas son traitement par X », annotée avec `negated = true`.

### 2.3 Interruption

Il s'agit d'un arrêt, d'une suspension, d'une interruption ou d'une fenêtre
thérapeutique d'un traitement. Exemples de déclencheurs : *arrêt, stop, interrompu,
suspension, interruption, fenêtre thérapeutique, nous arrêtons*.

## 3. Négation

`negated = true` lorsque le texte **affirme que l'événement n'a pas eu lieu** :

- « Pas de prescription d'apixaban ce jour. » → Prescription, `negated = true` ;
- « N'a jamais pris le ramipril 5 mg malgré l'ordonnance. » → Prise, `negated = true` ;
- « Poursuite du bisoprolol sans interruption. » → Interruption, `negated = true`.

**Portée.** La négation ne porte que sur la proposition qui contient le déclencheur. Dans
« Pas d'arrêt du Kardégic malgré épistaxis, mise sous oméprazole 20 mg », la Prescription
d'oméprazole n'est **pas** niée.

**Valeur inconnue.** Côté prédiction, `negated = null` signifie que le système ne s'est pas
prononcé. À l'évaluation, `null` est **différent** de `false` (voir section 9). Les
annotations de référence utilisent toujours `true` ou `false`.

Une négation n'implique pas l'absence de tous les attributs. Les attributs explicitement
cités sont conservés, par exemple la dose dans « N'a jamais pris le ramipril 5 mg ».

## 4. Temporalité

Il faut distinguer quatre notions, qui vont dans quatre champs différents :

| Notion                         | Champ       | Exemples                                  |
|--------------------------------|-------------|-------------------------------------------|
| Fréquence (rythme posologique) | `frequency` | `2x/j`, `matin et soir`, `si douleur`, `le soir` |
| Durée prescrite                | `duration`  | `pendant 7 jours`, `x 10j`, `au long cours` |
| Ancienneté d'une prise en cours| `since`     | `depuis 2 ans`, `depuis sa sortie d'hospitalisation` |
| Date ponctuelle                | `date`      | `hier`, `ce matin`, `le 12/03`, `il y a 3 jours` |

Dans « A pris 2 cp de ramipril 5 mg hier. », on annote `quantity = "2 cp"`,
`dose = "5 mg"`, `date = "hier"` et `frequency = null`. « hier » ou « ce matin » désigne
**quand** la prise a eu lieu, et non un rythme.

Cas limite : « depuis 48h » dans une Interruption désigne la date de l'arrêt (le moment
où il a eu lieu). On l'annote donc dans `date`. Le champ `since` est réservé aux Prises.

## 5. Événements hypothétiques ou envisagés

Les événements envisagés, conditionnels ou à discuter **ne sont pas annotés** :

- « Discuter l'introduction du tramadol si persistance des symptômes. » → aucune annotation ;
- « Un relais par apixaban pourra être envisagé en cas de récidive. » → aucune annotation ;
- « Introduction de l'atorvastatine à discuter lors de la prochaine consultation. » → aucune annotation.

Ces phrases figurent volontairement dans environ 15 % des documents, comme distracteurs.
Un système qui les extrait produit des faux positifs.

Une prescription **explicitement refusée** est en revanche annotée comme une Prescription
niée, car le texte se prononce sur l'événement. Exemple : « Il n'a pas été jugé utile de
prescrire X ».

## 6. Traitement habituel, prise effective et observance démontrée

`adherence` ∈ {`bonne`, `partielle`, `nulle`, `null`}. Ce champ n'est renseigné que si le
texte **énonce** l'observance. Mentionner un traitement ne prouve pas qu'il soit bien
pris.

| Formulation                                         | adherence   |
|-----------------------------------------------------|-------------|
| « Traitement habituel : X 5 mg 1x/j »               | `null`      |
| « Pt sous X depuis 2 ans »                          | `null`      |
| « Reçoit X …, bonne tolérance »                     | `null` (la tolérance n'est pas l'observance) |
| « A pris 2 cp de X hier »                           | `null` (prise ponctuelle) |
| « Prend bien son traitement par X »                 | `bonne`     |
| « Prise régulière de X », « Observance correcte : X » | `bonne`   |
| « Oublis fréquents de X », « de façon irrégulière »   | `partielle` |
| « Ne prend pas son traitement par X », « N'a jamais pris X malgré l'ordonnance », « Dit ne plus prendre X » | `nulle` (et `negated = true`) |

Le schéma v1 attribuait `bonne` par défaut à toute Prise. C'était une inférence injustifiée,
corrigée en v2.

## 7. Initiative d'une interruption

`initiative` ∈ {`patient`, `médecin`, `null`}. Ce champ n'est renseigné que si le texte
l'**énonce** :

- `patient` : « Le patient a interrompu X », « A arrêté de lui-même X », « à l'initiative
  du patient », ou un motif qui exprime la décision du patient (« décision du patient »,
  « refus des injections ») ;
- `médecin` : « Nous arrêtons X ce jour », ou « Fenêtre thérapeutique » (acte médical par
  définition, **décision à valider**) ;
- `null` : « Arrêt du X hier pour hyperkaliémie ». Le motif rend une décision médicale
  plausible, mais le texte ne la désigne pas.

Une Interruption niée (« Pas d'arrêt du X malgré … ») a toujours `initiative = null` :
sans arrêt, il n'y a pas d'initiateur.

Les motifs « oubli », « coût du traitement » ou « voyage » ne suffisent **pas** à
attribuer l'initiative. Le schéma v1 et l'extracteur par règles v1 le faisaient.

## 8. Valeurs inconnues, `evidence` et `medication_span`

- Une information absente du texte vaut `null`. On ne complète jamais avec une valeur
  habituelle ou une connaissance pharmacologique.
- Tout attribut textuel (`dose`, `quantity`, `frequency`, `duration`, `date`, `since`,
  `reason`) est une **sous-chaîne** de la phrase d'évidence. La casse peut différer. Le
  générateur le vérifie à chaque document.
- `quantity` (nombre d'unités : `2 cp`, `1 comprimé`) est distincte de `dose` (dosage
  unitaire : `5 mg`, `20 UI`).
- `evidence` contient les positions `[start, end)` de la phrase source dans le document
  et le texte de cette phrase.
- `medication_span` contient les positions de la mention du médicament.
- Le nom du médicament est conservé tel qu'il est écrit (`Kardégic`, `insuline
  glargine`). L'évaluation le normalise (minuscules, espaces).

## 9. Conventions d'évaluation (`src/adherence_extraction/evaluation.py`)

| Mode       | Clé d'appariement                                                    |
|------------|----------------------------------------------------------------------|
| `relaxed`  | type + médicament normalisé                                          |
| `polarity` | + `negated`                                                          |
| `strict`   | + `dose` + `frequency` pour Prescription et Prise                    |
| `extended` | strict + `duration` (Prescription) ; `quantity`, `date`, `since`, `adherence` (Prise) ; `date`, `reason`, `initiative` (Interruption) |

Règles de calcul :

- **Appariement un à un, par document, indépendant de l'ordre.** Pour chaque document, le
  nombre de TP est l'intersection des multiensembles de clés prédites et de référence. Un
  doublon prédit en surnombre compte comme FP. Un doublon de référence non retrouvé compte
  comme FN.
- **Normalisation des valeurs** avant comparaison :
  - minuscules ;
  - apostrophes typographiques unifiées ;
  - virgule décimale remplacée par un point ;
  - espace supprimé entre un nombre et son unité (`5 mg` = `5mg`) ;
  - espaces multiples fusionnés ;
  - ponctuation de bord retirée.

  Aucune autre équivalence n'est appliquée : `2x/j` ≠ `2 fois par jour`.
- **`null` ≠ `false`** pour `negated`, et `null` ≠ valeur pour tout attribut.
- **Micro** : P/R/F1 calculés sur les TP/FP/FN cumulés de tous les types.
- **Macro** : moyenne non pondérée des F1, P et R par type, **en excluant les classes
  absentes à la fois des prédictions et des références** (tp + fp + fn = 0). Les métriques
  d'une telle classe valent `null`.
- **Division par zéro** : une précision sans prédiction (tp + fp = 0) ou un rappel sans
  référence (tp + fn = 0) valent 0, dès lors que la classe est présente de l'autre côté.
- **Support** : nombre d'annotations de référence par type.

## 10. Cas ambigus

| Phrase | Décision | Justification |
|--------|----------|---------------|
| « Arrêt du Kardégic hier pour intervention chirurgicale programmée. » | initiative `null` | contexte médical probable mais non énoncé |
| « Fenêtre thérapeutique du X le 12/03 pour inefficacité. » | initiative `médecin` | acte médical par définition, **à valider** |
| « Arrêt du X hier pour décision du patient. » | initiative `patient` | le motif énonce la décision |
| « Arrêt du X hier pour oubli. » | initiative `null` | un oubli n'est pas une décision |
| « Pas d'arrêt du X malgré nausées. » | Interruption niée, reason = `nausées` | le motif est explicite même si l'arrêt n'a pas lieu |
| « Arrêt du X …, puis introduction du X 10 mg » | une Interruption + une Prescription | reprise du même médicament |
| « Reçoit X 5 mg 1x/j, bonne tolérance. » | Prise, adherence `null` | tolérance ≠ observance |
| « Oublis fréquents de X …, 850 mg 2x/j en théorie. » | dose/frequency annotées | posologie prescrite, pas la posologie réellement prise ; **à valider** |
| « Le patient dit ne plus prendre le X le matin. » | Prise niée, adherence `nulle`, frequency `le matin` | le rythme décrit le traitement arrêté |

Les décisions marquées **à valider** sont des choix méthodologiques. Elles doivent être
confirmées par un relecteur humain avant toute annotation de données réelles.
