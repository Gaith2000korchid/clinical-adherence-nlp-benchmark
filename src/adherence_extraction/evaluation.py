"""Évaluation comparative (Precision, Recall, F1)."""

from typing import List, Dict
from sklearn.metrics import precision_recall_fscore_support

def evaluate(predictions: List[Dict], gold: List[Dict]) -> Dict:
    """Calcul des métriques."""
    # TODO: matching des événements et calcul P/R/F1
    return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
