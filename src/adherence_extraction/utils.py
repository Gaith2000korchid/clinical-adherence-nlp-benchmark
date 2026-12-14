"""Utilitaires communs."""

def normalize_medication(name: str) -> str:
    """Normalisation simple des noms de médicaments."""
    return name.lower().strip()
