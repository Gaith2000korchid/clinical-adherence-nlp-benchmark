# Clinical Medication Adherence Extraction Benchmark

Benchmark reproductible et documenté pour extraire automatiquement l’observance thérapeutique (medication adherence) à partir de textes cliniques synthétiques annotés.

## Objectif

Comparer plusieurs approches d’extraction (règles, NLP classique, LLM local) sur les mêmes données, mesurer leurs performances (Precision, Recall, F1) et analyser leurs erreurs et limites.

Réalisable gratuitement avec Python, medkit et Ollama sur un ordinateur personnel.

## Stack

- Python 3.10+
- medkit (prétraitement et règles cliniques)
- Ollama (LLM local : Mistral, Llama 3, Phi-3...)
- spaCy / scikit-learn (approche NLP classique optionnelle)
- pytest

## Installation

```bash
git clone https://github.com/Gaith2000korchid/clinical-adherence-nlp-benchmark.git
cd clinical-adherence-nlp-benchmark
pip install -e .
# ou
pip install -r requirements.txt
```

Pour Ollama : https://ollama.com

## Structure

Voir le plan détaillé dans le repository.

## Prochaines étapes

1. Génération du corpus synthétique annoté
2. Implémentation des extracteurs (rules, nlp, llm)
3. Évaluation comparative
4. Documentation des résultats et limites

## Licence

MIT
