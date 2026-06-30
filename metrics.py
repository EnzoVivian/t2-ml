"""
Metricas de avaliacao do T2: P@1, MRR@5 e R@5.

Cada predicao e uma lista ranqueada (top-k) de product_ids.
O gabarito (matched_id) e o product_id correto.

Convencoes:
  - NO_MATCH: quando o gabarito e "NO_MATCH", a query nao tem produto
    correspondente no catalogo. Aqui consideramos acerto se o sistema
    tambem nao retornou nada (lista vazia). Contabilizamos essas queries
    separadamente para a analise qualitativa.
"""
from __future__ import annotations

from dataclasses import dataclass

NO_MATCH = "NO_MATCH"


@dataclass
class EvalResult:
    p_at_1: float
    mrr_at_5: float
    r_at_5: float
    n: int

    def __str__(self) -> str:
        return (
            f"P@1={self.p_at_1:.3f}  MRR@5={self.mrr_at_5:.3f}  "
            f"R@5={self.r_at_5:.3f}  (n={self.n})"
        )


def _rank_of(gold: str, predictions: list[str], k: int = 5) -> int:
    """Posicao 1-based do gold dentro do top-k; 0 se nao aparecer."""
    for i, pid in enumerate(predictions[:k], start=1):
        if pid == gold:
            return i
    return 0


def evaluate(
    golds: list[str],
    predictions: list[list[str]],
    k: int = 5,
) -> EvalResult:
    """
    golds:        lista de product_ids corretos (um por query)
    predictions:  lista de listas ranqueadas de product_ids (top-k)
    """
    assert len(golds) == len(predictions), "golds e predictions com tamanhos diferentes"

    n = len(golds)
    hits_at_1 = 0
    recall_at_5 = 0
    reciprocal_sum = 0.0

    for gold, preds in zip(golds, predictions):
        rank = _rank_of(gold, preds, k)
        if rank == 1:
            hits_at_1 += 1
        if rank != 0:
            recall_at_5 += 1
            reciprocal_sum += 1.0 / rank

    return EvalResult(
        p_at_1=hits_at_1 / n if n else 0.0,
        mrr_at_5=reciprocal_sum / n if n else 0.0,
        r_at_5=recall_at_5 / n if n else 0.0,
        n=n,
    )


if __name__ == "__main__":
    # exemplo do enunciado: posicoes 1, 3, 2 -> MRR ~= 0.61
    golds = ["A", "B", "C"]
    preds = [
        ["A", "x", "y", "z", "w"],          # pos 1
        ["x", "y", "B", "z", "w"],          # pos 3
        ["x", "C", "y", "z", "w"],          # pos 2
    ]
    print(evaluate(golds, preds))
