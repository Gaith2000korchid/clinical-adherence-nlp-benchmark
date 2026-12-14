"""Prétraitement des textes cliniques avec medkit."""

from medkit.core import Document
from medkit.core.text import TextDocument

def preprocess_text(text: str) -> TextDocument:
    """Nettoyage et segmentation basiques."""
    doc = TextDocument(text=text)
    # TODO: ajouter pipeline medkit (normalisation, segmentation)
    return doc
