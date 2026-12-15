# Résultats du schéma 2.1, générateur 2.1.0 (archivés)

Mesurés le 2026-12-15 après les arbitrages du schéma 2.1, **avec le générateur 2.1.0**,
avant les corrections linguistiques du générateur 2.1.1. Les résultats du générateur
corrigé sont dans `results/schema_2.1_gen2.1.1/` : **ne pas présenter les chiffres
ci-dessous comme ceux du générateur corrigé.**

Données **entièrement synthétiques** : ces chiffres ne mesurent pas la généralisation.

| Fichier | Contenu |
| --- | --- |
| `corpus_seed42.json` | corpus évalué (graine 42, 120 documents, générateur 2.1.0) ; octets d'origine, écrits sous Windows (CRLF) |
| `report_rules_spacy_seed42.json` | `run_benchmark.py --nlp` (règles + spaCy `fr_core_news_sm` 3.8.0, WSL, Python 3.14) |
| `report_rules_qwen3.5-4b_seed42.json` | `run_benchmark.py --llm --model qwen3.5:4b` (Windows, CPU, Python 3.12) |
| `multiseed_rules.json` | `run_multiseed.py --seeds 1-10` (Windows) |
| `multiseed_rules_spacy.json` | `run_multiseed.py --seeds 1-10 --nlp` (WSL) |
| `regimen_basis_analysis_seed42.json` | `analyze_regimen_basis.py` sur les deux rapports (calculé a posteriori, prédictions inchangées) |
| `regimen_basis_analysis_seed42_evaluator1.1.0.json` | même analyse, évaluateur 1.1.0 (appariement indépendant de l'ordre) |
| `source_snapshot/` | code et guide qui ont produit ces résultats (jamais commités ; base `ea6560a`) |
| `SHA256SUMS` | empreintes de tous les fichiers ci-dessus |

Le corpus a pour SHA-256 `cfc5f167…d539`, valeur inscrite dans les deux rapports. Il se
régénère à l'identique, fins de ligne mises à part, avec
`source_snapshot/scripts/generate_synthetic_data.py` (vérifié par
`tests/test_phase1_closure.py`).

**Anonymisation des chemins (2026-12-15).** Les champs `command`, `arguments` et
`corpus.path` des deux rapports contenaient des chemins absolus locaux. Ils ont été
remplacés par des chemins relatifs au projet, ou par `<externe>/nom` pour un fichier hors
du projet. Les autres contenus JSON (métriques, prédictions, environnement) sont identiques,
ce qui a été vérifié objet par objet. Empreintes avant anonymisation :

- rapport Qwen : `4025b53e299dca9f788ed5b93c2868cc3ab552474a6cdb9e64c1b1149252356e` (CRLF d'origine, désormais LF) ;
- rapport spaCy : `30fff86e1fe6cc1d1886dc3208f0b5162e452b1e10b1091b1af21fae58a584cb`.

F1 micro, graine 42 (générateur 2.1.0) :

| Extracteur | relaxed | polarity | strict | extended |
| --- | --- | --- | --- | --- |
| Règles | 1.000 | 1.000 | 1.000 | 1.000 |
| spaCy | 0.967 | 0.967 | 0.967 | 0.325 |
| qwen3.5:4b | 0.909 | 0.904 | 0.882 | 0.677 |

**Version de l'évaluateur.** Les rapports et `regimen_basis_analysis_seed42.json` ont été
calculés avec l'évaluateur **1.0.0**, dont l'appariement des attributs hors modes
(`regimen_basis`) dépendait de l'ordre des prédictions. L'évaluateur **1.1.0** apparie de
façon déterministe et indépendante de l'ordre (`docs/annotation_guidelines.md`, §9).
`regimen_basis_analysis_seed42_evaluator1.1.0.json` refait l'analyse sur les mêmes
prédictions archivées : chiffres identiques, aucune paire ambiguë. Les métriques des quatre
modes ne dépendent pas de cet appariement.

La comparaison avec le schéma 2.0 et l'analyse de sensibilité (prédictions 2.0
réévaluées aux conventions 2.1) sont dans `results/comparison/`.
