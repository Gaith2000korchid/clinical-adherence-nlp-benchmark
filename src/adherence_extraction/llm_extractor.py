"""Extracteur LLM local via Ollama."""

import ollama
from typing import List, Dict

def extract_with_llm(text: str, model: str = "mistral") -> List[Dict]:
    """Extraction structurée via prompt few-shot."""
    prompt = f"""
Extrait les événements d'observance thérapeutique du texte suivant au format JSON.
Types : Prescription, Prise, Interruption.

Texte : {text}

Réponds uniquement avec un JSON valide.
"""
    # response = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}])
    # TODO: parser la réponse
    return []
