"""Génération de textes cliniques synthétiques annotés."""

import json
from pathlib import Path

def generate_sample(n: int = 10):
    samples = []
    # TODO: génération réaliste avec variations, négations, etc.
    for i in range(n):
        samples.append({
            "id": f"sample_{i}",
            "text": "Le patient prend du paracétamol 1g 3x/jour depuis 5 jours. Arrêt hier pour douleurs gastriques.",
            "annotations": [
                {"type": "Prise", "medication": "paracétamol", "posology": "1g 3x/jour"},
                {"type": "Interruption", "reason": "douleurs gastriques"}
            ]
        })
    return samples

if __name__ == "__main__":
    data = generate_sample(50)
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    with open("data/raw/synthetic_samples.json", "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Généré {len(data)} échantillons.")
