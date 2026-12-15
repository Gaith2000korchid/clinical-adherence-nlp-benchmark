# Résultats du schéma 2.1, générateur 2.1.1 (courants)

Mesurés le 2026-12-15 avec le générateur 2.1.1, qui corrige la langue du générateur
2.1.0, et avec la règle précisée de `regimen_basis` pour les prises irrégulières
(prompt LLM et extracteurs). Données **entièrement synthétiques** : ces chiffres ne
mesurent pas la généralisation. Les règles ont été écrites en regardant les gabarits.

| Fichier | Contenu |
| --- | --- |
| `corpus_seed42.json` | corpus évalué (graine 42, 120 documents), SHA-256 `4933e52b…648d`, identique sous Windows et Linux |
| `report_rules_spacy_seed42.json` | `run_benchmark.py --nlp` (règles + spaCy `fr_core_news_sm` 3.8.0, WSL, Python 3.14) |
| `report_rules_qwen3.5-4b_seed42.json` | `run_benchmark.py --llm --model qwen3.5:4b` (Windows, CPU, Python 3.12, température 0, graine 42) |
| `multiseed_rules.json` | `run_multiseed.py --seeds 1-10` (WSL) |
| `multiseed_rules_spacy.json` | `run_multiseed.py --seeds 1-10 --nlp` (WSL) |
| `regimen_basis_analysis_seed42.json` | `analyze_regimen_basis.py` sur les deux rapports |
| `regimen_basis_analysis_seed42_evaluator1.1.0.json` | même analyse, évaluateur 1.1.0 (appariement indépendant de l'ordre) |
| `SHA256SUMS` | empreintes des fichiers ci-dessus |

Le code qui a produit ces résultats est celui de l'arbre de travail au moment de la
clôture de la phase 1, sur la base `ea6560a` (non commité, `dirty: true` dans les
rapports). Il deviendra traçable après le commit de clôture.

F1 micro, graine 42 :

| Extracteur | relaxed | polarity | strict | extended |
| --- | --- | --- | --- | --- |
| Règles | 1.000 | 1.000 | 1.000 | 0.986 |
| spaCy | 0.967 | 0.967 | 0.967 | 0.325 |
| qwen3.5:4b | 0.909 | 0.895 | 0.873 | 0.704 |

**Version de l'évaluateur.** Les rapports et `regimen_basis_analysis_seed42.json` ont été
calculés avec l'évaluateur **1.0.0**, dont l'appariement des attributs hors modes
(`regimen_basis`) dépendait de l'ordre des prédictions. L'évaluateur **1.1.0** apparie de
façon déterministe et indépendante de l'ordre (`docs/annotation_guidelines.md`, §9).
`regimen_basis_analysis_seed42_evaluator1.1.0.json` refait l'analyse sur les mêmes
prédictions archivées : chiffres identiques, aucune paire ambiguë. Les métriques des quatre
modes ne dépendent pas de cet appariement.

Une revue indépendante a montré qu'avec l'évaluateur 1.0.0, inverser l'ordre des
prédictions de Qwen faisait passer l'accuracy de `regimen_basis` de 0.4394 à 0.4242
(document `synth_v2_s42_0027` : deux Prises de sertraline prédites). Avec l'évaluateur
1.1.0, toute permutation donne 0.4394 : la prédiction dont l'`evidence` recouvre la phrase
de référence est retenue. La comparaison `results/comparison/gen_2.1.0_vs_2.1.1.json`
(évaluateur 1.0.0) est inchangée sous 1.1.0.

La comparaison avec le générateur 2.1.0 est dans
`results/comparison/gen_2.1.0_vs_2.1.1.json`.
