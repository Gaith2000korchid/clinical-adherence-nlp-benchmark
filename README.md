# Clinical Medication Adherence Extraction Benchmark

Benchmark reproductible pour extraire automatiquement les événements d'**observance thérapeutique** (prescription, prise, interruption d'un médicament) à partir de comptes-rendus cliniques courts en français.

## Objectif

Comparer plusieurs approches d'extraction sur les mêmes données annotées, mesurer leurs performances (précision, rappel, F1) et analyser leurs erreurs :

| Approche | Module | État |
| --- | --- | --- |
| Règles (expressions régulières + lexique) | `rules_extractor.py` | ✅ implémentée |
| LLM local via Ollama (prompt few-shot, sortie JSON) | `llm_extractor.py` | ✅ implémentée |
| NLP classique (spaCy : lemmes, syntaxe, entités + lexique) | `nlp_extractor.py` | ✅ implémentée |

Exemple : pour le texte « Patient de 67 ans, suivi pour une HTA. Arrêt du ramipril il y a une semaine pour toux sèche. », l'extracteur par règles renvoie :

```json
{
  "type": "Interruption",
  "medication": "ramipril",
  "date": "il y a une semaine",
  "reason": "toux sèche",
  "initiative": "médecin",
  "negated": false,
  "evidence": {"start": 39, "end": 92, "text": "Arrêt du ramipril il y a une semaine pour toux sèche."}
}
```

Tout tourne en local et gratuitement : Python, plus spaCy et un modèle français pour l'approche NLP, et Ollama pour l'approche LLM.

## Installation

Python 3.10 ou plus récent est requis.

```bash
git clone https://github.com/Gaith2000korchid/clinical-adherence-nlp-benchmark.git
cd clinical-adherence-nlp-benchmark
pip install -e .            # ajouter [dev] pour pytest : pip install -e ".[dev]"
```

`pip install -e .` installe toutes les dépendances déclarées (medkit, spaCy, scikit-learn, ollama…).

Pour la partie déjà implémentée, il en faut beaucoup moins :

- **Règles et évaluation :** Python pur.
- **Extracteur NLP :** `spacy` et un modèle français : `python -m spacy download fr_core_news_sm` (ou `fr_core_news_md`).
- **Extracteur LLM :** le seul paquet requis est `ollama`.

Les scripts de `scripts/` fonctionnent aussi sans installation du paquet : ils ajoutent `src/` au chemin d'import.

Sous Linux, `pip install -e .` compile `pysimstring` (dépendance de medkit) : installez d'abord un compilateur C++ (`sudo apt install -y build-essential python3-dev` sous Ubuntu). Si seul le benchmark vous intéresse, `pip install spacy ollama` suffit.

### Windows avec Smart App Control : passer par WSL

Sous Windows 11, **Smart App Control** peut empêcher spaCy de se charger :

```text
ImportError: DLL load failed while importing cy: Une stratégie de contrôle d'application a bloqué ce fichier.
```

La DLL bloquée est celle de `blis`, une dépendance de spaCy, refusée parce qu'elle n'est pas signée. Réinstaller spaCy ou recréer l'environnement ne change rien. Plutôt que de désactiver cette protection, utilisez WSL (Linux dans Windows), où elle ne s'applique pas. Dans un PowerShell administrateur :

```powershell
wsl --install -d Ubuntu
```

Puis, dans le terminal Ubuntu :

```bash
sudo apt update && sudo apt install -y python3-venv build-essential python3-dev git
git clone https://github.com/Gaith2000korchid/clinical-adherence-nlp-benchmark.git
cd clinical-adherence-nlp-benchmark
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
python -m spacy download fr_core_news_sm
python scripts/run_benchmark.py --nlp
```

Les règles et l'extracteur LLM fonctionnent normalement sous Windows. Seul `--nlp` a besoin de WSL dans ce cas.

Pour `--llm` depuis WSL, `localhost` ne joint pas l'Ollama lancé côté Windows sans réglage réseau (mode réseau « mirrored » de WSL). Le plus simple est de lancer `--llm` depuis Windows.

## Générer les données

```bash
python scripts/generate_synthetic_data.py
```

Produit `data/raw/synthetic_samples_schema2.1_gen2.1.1.json` : 120 comptes-rendus **synthétiques** annotés au schéma 2.1 par la version 2.1.1 du générateur, avec une graine fixe. Le fichier est identique d'une exécution à l'autre et d'un système à l'autre (fins de ligne LF). Le fichier contient ses métadonnées (`schema_version`, `generator_version`, `seed`, `synthetic: true`) et la liste `documents`.

Le schéma d'annotation (types, négation, temporalité, observance, `regimen_basis`, initiative, refus, valeurs inconnues, cas ambigus, historique des versions) est décrit dans [docs/annotation_guidelines.md](docs/annotation_guidelines.md). Les corpus v1 (simple liste) et 2.0 sont refusés par le benchmark ; les résultats, le corpus et le code 2.0 sont archivés dans [results/schema_2.0/](results/schema_2.0/), et ceux du générateur 2.1.0 dans [results/schema_2.1/](results/schema_2.1/).

Le générateur 2.1.1 ne corrige que la langue : genre des médicaments, articles, élisions, « d'elle-même », « prescrite », « 2 sachets ». Il garde les mêmes tirages aléatoires et les mêmes conventions qu'en 2.1.0 ; à graine égale, les documents se correspondent un à un, et seule la quantité « N sachet » devient « N sachets » dans les annotations.

### Valider un corpus

```bash
python scripts/validate_corpus.py data/raw/synthetic_samples_schema2.1_gen2.1.1.json [autre_corpus.json ...]
```

Tout corpus évalué (généré ou externe) est validé : structure, champs autorisés par type, valeurs catégorielles, positions `evidence` / `medication_span`, attributs présents dans la phrase source, conventions du schéma 2.1. Le benchmark refuse un corpus invalide.

Les textes varient le style :

- abréviations (`1g 3x/j`, `cp`, `Rx :`, `x 7j`) ;
- négations (« Pas d'arrêt du… », « N'a jamais pris… ») ;
- scénarios à plusieurs événements (relais thérapeutique, reprise après arrêt…) ;
- phrases à plusieurs médicaments (« Traitement habituel : X 5 mg 1x/j et Y 850 mg 2x/j ») ;
- prises ponctuelles distinguant quantité, dose et date (« A pris 2 cp de X 5 mg hier ») ;
- non-prises distinguées de la non-observance (« A oublié sa prise de X hier », « refuse de prendre le X prescrit ») ;
- distracteurs non annotés : hypothèses (« Discuter l'introduction du X si… ») et propositions refusées (« Un traitement par X a été proposé, refusé par le patient »).

Options : `--n 200`, `--seed 1`, `--output chemin.json`.

Le dossier `data/raw/` est ignoré par git : régénérez le fichier après un clone. Le benchmark le génère de lui-même s'il est absent. Les corpus figés (challenge sets, futur jeu indépendant) iront dans `data/frozen/`, versionné, et les résultats de référence dans `results/`.

## Lancer le benchmark

**Règles seules** (une fraction de seconde) :

```bash
python scripts/run_benchmark.py
```

**Règles + NLP spaCy**, côte à côte (environ 1 s) :

```bash
python scripts/run_benchmark.py --nlp
```

**Règles + LLM**, ou les trois extracteurs ensemble :

```bash
python scripts/run_benchmark.py --llm --model qwen3.5:4b --limit 20
python scripts/run_benchmark.py --nlp --llm --model qwen3.5:4b --limit 20
```

| Option | Rôle |
| --- | --- |
| `--data PATH` | corpus JSON au schéma 2.1, validé avant évaluation (défaut : `data/raw/synthetic_samples_schema2.1_gen2.1.1.json`, généré s'il manque ; un corpus produit par une autre version du générateur est signalé) |
| `--report PATH` | exporte un rapport JSON : environnement, versions, git, empreinte SHA-256 du corpus, durées, erreurs, métriques des quatre modes, analyse de `regimen_basis` et prédictions individuelles ; les chemins y sont relatifs au projet |
| `--nlp` | lance aussi l'extracteur NLP spaCy |
| `--llm` | lance aussi l'extracteur LLM |
| `--model` | modèle Ollama à utiliser (défaut : `mistral`) |
| `--limit N` | n'évalue que les N premiers textes : le LLM est lent (~10 s/texte avec un modèle 4B sur CPU) |
| `--examples N` | nombre d'exemples affichés (défaut : 5, `0` pour aucun) |

Le script affiche trois blocs :

- **Résumé :** le nombre d'événements extraits par type, comparé à la référence.
- **Exemples :** quelques textes, avec la référence et la sortie de chaque extracteur.
- **Métriques :** précision, rappel, F1 et support par type, micro et macro, dans les quatre modes d'évaluation, avec la durée et le nombre d'erreurs techniques de chaque extracteur, puis l'accord sur `regimen_basis` et son analyse indépendante (mesurés à part, hors des quatre modes).

**Plusieurs graines**, de façon reproductible (le résultat contient le SHA-256 de chaque corpus généré) :

```bash
python scripts/run_multiseed.py --seeds 1-10 --n 120 --output results/schema_2.1_gen2.1.1/multiseed_rules.json
python scripts/run_multiseed.py --seeds 1-10 --nlp --output results/schema_2.1_gen2.1.1/multiseed_rules_spacy.json
```

**Analyse de `regimen_basis`** à partir de rapports existants, sans relancer les extracteurs. Les rapports doivent porter sur le même corpus :

```bash
python scripts/analyze_regimen_basis.py RAPPORT_SPACY.json RAPPORT_QWEN.json --output analyse.json
```

Le script calcule :

- la distribution des classes de référence (toutes les Prises) ;
- les références appariées et non appariées ;
- la matrice de confusion et P/R/F1 par classe, `null` comptant comme une classe ;
- la macro-F1 et l'accuracy ;
- une baseline constante `null` calculée sur la même population ;
- les mêmes mesures sur la population commune, c'est-à-dire les références appariées par tous les extracteurs.

### Modes d'évaluation

| Mode | Un événement prédit est correct si… |
| --- | --- |
| `relaxed` | même type et même médicament normalisé |
| `polarity` | + même négation (`null` ≠ `false`) |
| `strict` | + même dose et même fréquence (Prescription, Prise) |
| `extended` | + durée (Prescription) ; quantité, date, ancienneté, observance (Prise) ; date, motif, initiative (Interruption) |

L'appariement est un à un, par document et indépendant de l'ordre ; un doublon prédit compte comme faux positif. La macro-moyenne exclut les types absents à la fois des prédictions et des références. Pour `regimen_basis`, les paires référence / prédiction sont formées sans dépendre de l'ordre des listes (évaluateur 1.1.0) : positions d'`evidence`, puis de `medication_span`, puis accord des autres attributs, sans jamais utiliser `regimen_basis` lui-même. Les cas indécidables sont exclus et comptés à part. Limitations assumées en 2.1 : la quantité des Prescriptions n'est pas évaluée en mode `extended`, et `regimen_basis` est hors des quatre modes. Les conventions complètes sont dans [docs/annotation_guidelines.md](docs/annotation_guidelines.md#9-conventions-dévaluation-srcadherence_extractionevaluationpy).

## Tests

```bash
pip install pytest pytest-cov
python -m pytest --cov=adherence_extraction --cov=scripts --cov-report=term-missing
```

Les tests n'utilisent ni réseau, ni GPU, ni serveur Ollama (le client LLM est simulé) ; les tests spaCy sont ignorés si le modèle français est absent. Ils couvrent la reproductibilité et la cohérence du générateur, la validation des corpus, les quatre modes d'évaluation, les négations, les doses multiples, les doublons, les documents vides, le parsing JSON du LLM et ses erreurs techniques, le script multi-graines, un test de régression par arbitrage du schéma 2.1 ([tests/test_arbitrages_2_1.py](tests/test_arbitrages_2_1.py)), et les contrôles de clôture de la phase 1 ([tests/test_phase1_closure.py](tests/test_phase1_closure.py)). Ces derniers portent sur la langue du générateur, sa correspondance avec la version 2.1.0 et l'analyse de `regimen_basis`. Ils vérifient aussi les empreintes des résultats archivés et l'absence de chemins personnels dans `results/`.

Le workflow [.github/workflows/tests.yml](.github/workflows/tests.yml) sépare trois jobs : tests unitaires avec couverture (sans spaCy), tests spaCy (avec `fr_core_news_sm`), puis validation du corpus et benchmark par règles (graine 42 et graines 1 à 10), dont les résultats sont publiés comme artefacts.

### Note sur spaCy

L'extracteur NLP charge `fr_core_news_md`, ou à défaut `fr_core_news_sm`. Si spaCy ou le modèle manque, ou si spaCy ne peut pas être chargé (voir [Smart App Control](#windows-avec-smart-app-control--passer-par-wsl)), le benchmark affiche la cause et continue sans l'extracteur NLP. Appelée directement, `extract_with_nlp()` renvoie `[]`.

### Note sur Ollama

L'extracteur LLM suppose :

1. qu'**Ollama est installé et lancé** ([ollama.com](https://ollama.com)), avec `ollama serve` ou l'application de bureau ;
2. que **le modèle est téléchargé**, par exemple `ollama pull qwen3.5:4b` ou `ollama pull mistral` ; `ollama list` montre les modèles présents.

L'hôte par défaut est `http://localhost:11434`. Vous pouvez le changer avec la variable d'environnement `OLLAMA_HOST`.

Si une de ces conditions manque, **rien ne plante**. Le benchmark affiche un message explicatif, par exemple :

```text
[!] Extracteur LLM ignoré : Modèle 'mistral' non disponible localement.
    Téléchargez-le : ollama pull mistral (modèles présents : qwen3.5:4b)
```

Il continue alors sans l'extracteur LLM. Appelée directement, `extract_with_llm()` renvoie `[]` et signale l'erreur sur la console.

## Résultats mesurés

Schéma 2.1, **générateur 2.1.1**, corpus synthétique par défaut (120 textes, graine 42, 216 événements, SHA-256 `4933e52b…`). F1 micro par mode. spaCy a tourné sous WSL avec `fr_core_news_sm` 3.8.0, le LLM en local sur CPU (Windows, température 0). Les durées dépendent de la machine. Rapports complets : [results/schema_2.1_gen2.1.1/](results/schema_2.1_gen2.1.1/).

| Extracteur | relaxed | polarity | strict | extended | Durée moyenne |
| --- | --- | --- | --- | --- | --- |
| Règles | 1.000 | 1.000 | 1.000 | 0.986 | ~0,5 ms par texte |
| NLP spaCy `fr_core_news_sm` | 0.967 | 0.967 | 0.967 | 0.325 | ~13 ms par texte |
| LLM `qwen3.5:4b` | 0.909 | 0.895 | 0.873 | 0.704 | ~7,4 s par texte |

Sur les graines 1 à 10 (120 textes chacune, `run_multiseed.py`) :

- **règles** : 1.000 en relaxed, polarity et strict, et 0.991 ± 0.005 en extended ;
- **spaCy** : 0.977 ± 0.008 en relaxed et 0.357 ± 0.035 en extended.

**Ces chiffres ne mesurent pas la généralisation.** Les règles ont été écrites en regardant les gabarits du générateur, et changer de graine ne change pas les gabarits. Un jeu de test indépendant reste à constituer.

### `regimen_basis` (hors des quatre modes)

Population : les 66 Prises de référence, réparties en 43 `null`, 17 `reported_actual` et 6 `prescribed`. Les trois extracteurs apparient les 66 Prises, sans référence non appariée ni paire ambiguë : la comparaison porte donc sur la même population. Ces chiffres sont calculés avec l'évaluateur 1.1.0 et identiques à ceux de la version 1.0.0, qui dépendait de l'ordre des prédictions. La baseline constante « toujours `null` » obtient une accuracy de 0.652 et une macro-F1 de 0.263.

| Extracteur | Accuracy | Macro-F1 | F1 `null` | F1 `prescribed` | F1 `reported_actual` |
| --- | --- | --- | --- | --- | --- |
| Règles | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| spaCy | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| qwen3.5:4b | 0.439 | 0.305 | 0.429 | 0.000 | 0.486 |

Qwen fait moins bien que la baseline `null` en accuracy et à peine mieux en macro-F1. Il répond `reported_actual` pour 31 des 43 Prises dont la base est indéterminée, et pour 5 des 6 posologies prescrites.

Lecture des écarts :

- **Règles** : les 3 erreurs du mode `extended` sont des phrases « A arrêté d'elle-même … ». La regex d'initiative attend « de elle-même », la forme fautive des gabarits 2.1.0. Ce surajustement aux gabarits, révélé par la correction linguistique, n'a volontairement pas été corrigé dans cette version.
- **spaCy** perd le second médicament des listes « Rx : X … ; Y … » (tous ses faux négatifs) ; son score `extended` est bas parce qu'il n'extrait ni date, ni motif, ni durée, ni observance.
- **LLM** : 29 faux positifs en relaxed, dont 9 hypothèses et 9 propositions refusées extraites comme événements. Ses exemples few-shot n'utilisent volontairement aucune formulation des gabarits.

### Générateur 2.1.0 → 2.1.1

Les mêmes 120 documents changent de formulation dans 27 cas ([results/comparison/gen_2.1.0_vs_2.1.1.json](results/comparison/gen_2.1.0_vs_2.1.1.json)). Les résultats du générateur 2.1.0 restent archivés dans [results/schema_2.1/](results/schema_2.1/) et ne valent pas pour le générateur corrigé.

| Extracteur | relaxed | polarity | strict | extended | `regimen_basis` accuracy / macro-F1 |
| --- | --- | --- | --- | --- | --- |
| Règles | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 0.986 | 1.000 / 1.000 → 1.000 / 1.000 |
| spaCy | 0.967 → 0.967 | 0.967 → 0.967 | 0.967 → 0.967 | 0.325 → 0.325 | 1.000 / 1.000 → 1.000 / 1.000 |
| qwen3.5:4b | 0.909 → 0.909 | 0.904 → 0.895 | 0.882 → 0.873 | 0.677 → 0.704 | 0.455 / 0.490 → 0.439 / 0.305 |

Les écarts de Qwen ne s'attribuent pas à la seule langue. Son prompt a aussi changé (règle de la prise irrégulière), et ses prédictions diffèrent sur 16 des 93 documents dont le texte est resté identique.

### Comparaison avec le schéma 2.0

| Extracteur | relaxed 2.0 → 2.1 | polarity | strict | extended |
| --- | --- | --- | --- | --- |
| Règles | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 | 1.000 → 1.000 |
| spaCy | 0.963 → 0.967 | 0.963 → 0.967 | 0.963 → 0.967 | 0.312 → 0.325 |
| qwen3.5:4b | 0.915 → 0.909 | 0.906 → 0.904 | 0.889 → 0.882 | 0.684 → 0.677 |

Ce tableau compare le schéma 2.0 au schéma 2.1 avec le générateur 2.1.0. À graine égale, **les documents diffèrent** (nouveaux gabarits 2.1) : les écarts mêlent changement de documents, de conventions et d'extracteurs.

**Analyse de sensibilité.** Pour isoler l'effet des seules conventions, les références 2.0 ont été ré-étiquetées aux conventions 2.1 et les prédictions 2.0 archivées réévaluées ([results/comparison/](results/comparison/)) :

- 13 annotations sur 226 changent, uniquement des attributs du mode `extended` ;
- les modes relaxed, polarity et strict sont inchangés ;
- en `extended`, les règles 2.0 passent de 1.000 à 0.943, spaCy de 0.312 à 0.321 et Qwen de 0.684 à 0.680.

## Structure du dépôt

```text
├── data/
│   ├── raw/                  # corpus synthétique généré (ignoré par git)
│   ├── annotated/            # réservé aux futures annotations (ignoré par git)
│   └── frozen/               # futurs corpus figés, versionnés (à créer)
├── results/
│   ├── schema_2.0/           # résultats, corpus et code archivés du schéma 2.0
│   ├── schema_2.1/           # schéma 2.1, générateur 2.1.0 : résultats, corpus et code archivés
│   ├── schema_2.1_gen2.1.1/  # schéma 2.1, générateur 2.1.1 (corrigé) : résultats courants
│   └── comparison/           # 2.0 vs 2.1, analyse de sensibilité, 2.1.0 vs 2.1.1
├── docs/
│   └── annotation_guidelines.md     # schéma d'annotation 2.1, conventions d'évaluation, historique
├── notebooks/                # analyses exploratoires
├── scripts/
│   ├── generate_synthetic_data.py   # générateur de comptes-rendus annotés
│   ├── validate_corpus.py           # validation d'un corpus (généré ou externe)
│   ├── run_benchmark.py             # exécution des extracteurs + évaluation
│   ├── run_multiseed.py             # benchmark reproductible sur plusieurs graines
│   └── analyze_regimen_basis.py     # analyse de regimen_basis depuis des rapports
├── src/adherence_extraction/
│   ├── rules_extractor.py    # extracteur par règles (regex + lexique)
│   ├── llm_extractor.py      # extracteur LLM local (Ollama)
│   ├── nlp_extractor.py      # extracteur NLP classique (spaCy)
│   ├── evaluation.py         # P / R / F1, quatre modes, accord sur regimen_basis
│   ├── corpus.py             # chargement et validation des corpus
│   ├── preprocessing.py      # prétraitement medkit (ébauche)
│   └── utils.py
└── tests/
```

## Limites actuelles

- **Corpus purement synthétique.** Les 120 textes viennent de gabarits : vocabulaire limité (20 médicaments), phrases courtes et bien formées, une phrase par événement. Les scores ne disent rien des performances sur de vrais comptes-rendus.
- **Pas encore de jeu de test indépendant.** Les règles ont été écrites en regardant les gabarits ; leurs scores sur ce corpus mesurent la cohérence avec les gabarits, pas la généralisation. Changer de graine ne change pas les gabarits.
- **Comparaison exacte des valeurs.** Après normalisation légère (casse, espaces, virgule décimale), `2x/j` et `2 fois par jour` restent différents en mode strict.
- **Extracteur NLP limité.** Il n'extrait que le type, le médicament, la négation, la dose, la quantité et la fréquence : ni date, ni motif, ni durée, ni observance, d'où un score `extended` bas. Il perd le second médicament d'une liste séparée par « ; » (« Rx : X … ; Y … »). Il dépend du lexique des règles pour repérer les médicaments. Le prétraitement medkit (`preprocessing.py`) reste une ébauche.
- **Registre télégraphique du texte généré.** Le générateur 2.1.1 corrige les erreurs d'accord et d'élision du 2.1.0. Il garde en revanche un style de note clinique sans article devant certains médicaments (« Le patient prend amoxicilline 1g… », « Pt reçoit paracétamol… »). Les motifs sont un vocabulaire contrôlé au masculin générique (« décision du patient »), y compris pour une patiente.
- **Lexique des règles.** Le lexique ne gère pas les variantes sans accent (« levothyroxine ») et ne couvre qu'une centaine de médicaments, plus quelques familles reconnues par suffixe.

## Licence

MIT
