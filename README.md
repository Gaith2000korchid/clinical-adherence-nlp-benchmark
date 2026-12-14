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

Produit `data/raw/synthetic_samples.json`, soit 120 comptes-rendus annotés générés avec une graine fixe : le fichier est identique d'une exécution à l'autre.

Les textes varient le style :

- abréviations (`1g 3x/j`, `cp`, `Rx :`, `x 7j`) ;
- négations (« Pas d'arrêt du… », « N'a jamais pris… ») ;
- scénarios à plusieurs événements (relais thérapeutique, reprise après arrêt…).

Options : `--n 200`, `--seed 1`, `--output chemin.json`.

Le dossier `data/raw/` est ignoré par git : régénérez le fichier après un clone. Le benchmark le génère de lui-même s'il est absent.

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
| `--nlp` | lance aussi l'extracteur NLP spaCy |
| `--llm` | lance aussi l'extracteur LLM |
| `--model` | modèle Ollama à utiliser (défaut : `mistral`) |
| `--limit N` | n'évalue que les N premiers textes : le LLM est lent (~10 s/texte avec un modèle 4B sur CPU) |
| `--examples N` | nombre d'exemples affichés (défaut : 5, `0` pour aucun) |

Le script affiche trois blocs :

- **Résumé :** le nombre d'événements extraits par type, comparé à la référence.
- **Exemples :** quelques textes, avec la référence et la sortie de chaque extracteur.
- **Métriques :** précision, rappel et F1 par type, global (micro) et macro, avec la durée de chaque extracteur.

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

## Résultats attendus

Résultats sur les 120 textes synthétiques. spaCy a tourné sous WSL avec `fr_core_news_sm` 3.8.0, le LLM en local sur CPU. Les durées dépendent de la machine.

| | Précision | Rappel | F1 (micro) | Durée |
| --- | --- | --- | --- | --- |
| Règles | 1.000 | 1.000 | 1.000 | ~0,1 s au total |
| NLP spaCy `fr_core_news_sm` | 1.000 | 1.000 | 1.000 | ~10 ms par texte |
| LLM `qwen3.5:4b` | 0.976 | 0.963 | 0.969 | ~10 s par texte |

**Les scores parfaits des règles et de spaCy ne prouvent pas qu'ils généralisent.** Les deux ont été mis au point en regardant les formulations du générateur, et l'extracteur spaCy réutilise le lexique des règles. Sur ce corpus, ils reconnaissent par construction les patterns qu'il produit. Sur des comptes-rendus réels (autres tournures, fautes de frappe, médicaments hors lexique), leurs performances seront nettement plus basses. L'apport de spaCy, la lemmatisation, ne se voit pas ici : elle reconnaît des formes conjuguées (« nous arrêtons », « il prenait ») que le générateur ne produit pas.

Le vrai intérêt du benchmark est **la comparaison avec le LLM**. Celui-ci n'a vu que deux exemples et une consigne, et n'a pas été ajusté au générateur. Son score donne une idée de ce qu'une approche générique obtient sans travail spécifique. Ses erreurs, en particulier sur les négations et la recopie exacte des attributs, montrent ce qui reste difficile.

## Structure du dépôt

```text
├── data/
│   ├── raw/                  # corpus synthétique généré (ignoré par git)
│   └── annotated/            # réservé aux futures annotations (ignoré par git)
├── docs/                     # documentation
├── notebooks/                # analyses exploratoires
├── scripts/
│   ├── generate_synthetic_data.py   # générateur de comptes-rendus annotés
│   └── run_benchmark.py             # exécution des extracteurs + évaluation
├── src/adherence_extraction/
│   ├── rules_extractor.py    # extracteur par règles (regex + lexique)
│   ├── llm_extractor.py      # extracteur LLM local (Ollama)
│   ├── nlp_extractor.py      # extracteur NLP classique (spaCy)
│   ├── evaluation.py         # précision / rappel / F1
│   ├── preprocessing.py      # prétraitement medkit (ébauche)
│   └── utils.py
└── tests/
```

## Limites actuelles

- **Corpus purement synthétique.** Les 120 textes viennent de gabarits : vocabulaire limité (20 médicaments), phrases courtes et bien formées, une phrase par événement. Les scores ne disent rien des performances sur de vrais comptes-rendus.
- **Matching simple.** Un événement prédit est correct s'il a le même type et le même médicament (casse ignorée) qu'un événement de référence du même texte. La négation, la dose, la fréquence, le motif et la date ne sont pas évalués : un extracteur qui rate une négation n'est pas pénalisé.
- **Quelques annotations de référence imparfaites.** Pour certaines négations de prise, le générateur annote une dose ou une ancienneté de traitement (`since`) absentes du texte. C'est sans effet sur les métriques actuelles, mais à corriger avant d'évaluer les attributs.
- **Extracteur NLP limité.** Il n'extrait que le type, le médicament, la négation, la dose et la fréquence : ni date, ni motif, ni durée. Il dépend aussi du lexique des règles pour repérer les médicaments. Le prétraitement medkit (`preprocessing.py`) reste une ébauche.
- **Lexique des règles.** Le lexique ne gère pas les variantes sans accent (« levothyroxine ») et ne couvre qu'une centaine de médicaments, plus quelques familles reconnues par suffixe.

## Licence

MIT
