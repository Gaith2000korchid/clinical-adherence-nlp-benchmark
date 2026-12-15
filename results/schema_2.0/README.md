# Résultats du schéma d'annotation 2.0 (archivés)

Résultats mesurés le 2026-12-14 avec le schéma 2.0, avant les arbitrages
méthodologiques du schéma 2.1. Conservés pour la traçabilité : **ne pas
comparer directement aux résultats 2.1**, les conventions et les documents diffèrent
(voir docs/annotation_guidelines.md, section « Historique des versions »).

| Fichier | Contenu |
| --- | --- |
| `corpus_seed42.json` | corpus synthétique 2.0 (graine 42, 120 documents) évalué |
| `report_rules_spacy_seed42.json` | rapport `run_benchmark.py --nlp` (règles + spaCy `fr_core_news_sm` 3.8.0, WSL) |
| `report_rules_qwen3.5-4b_seed42.json` | rapport `run_benchmark.py --llm --model qwen3.5:4b` (Windows, CPU) |
| `multiseed_summary.json` | métriques règles et spaCy sur les graines 1 à 10 (120 documents chacune) |
| `source_snapshot/` | copie du code 2.0 qui a produit ces résultats (non commité à l'époque, base `ea6560a`) |
| `SHA256SUMS` | empreintes du code et du corpus |

F1 micro, graine 42 :

| Extracteur | relaxed | polarity | strict | extended |
| --- | --- | --- | --- | --- |
| Règles | 1.000 | 1.000 | 1.000 | 1.000 |
| spaCy | 0.963 | 0.963 | 0.963 | 0.312 |
| qwen3.5:4b | 0.915 | 0.906 | 0.889 | 0.684 |

Données entièrement synthétiques : ces chiffres ne mesurent pas la généralisation.

**Anonymisation des chemins (2026-12-15).** Les champs `command`, `arguments` et
`corpus.path` des deux rapports contenaient des chemins absolus locaux. Ils ont été
remplacés par des chemins relatifs au projet, ou par `<externe>/nom` pour un fichier hors
du projet. Le reste du contenu JSON est identique (vérifié objet par objet). Le rapport
Qwen, écrit sous Windows, est passé de CRLF à LF. Empreinte du rapport spaCy avant
anonymisation : `b2674d43b68c896fa9ad4b63f31a87d16736d459d8ee92bd2bbacd2f3819219a`.
L'empreinte d'origine du rapport Qwen n'avait pas été relevée.

`SHA256SUMS` garde les chemins d'origine relatifs à la racine du projet. Les sources sont
dans `source_snapshot/` et le corpus dans ce dossier (`tests/test_phase1_closure.py`
résout ces chemins).
