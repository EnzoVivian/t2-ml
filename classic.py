"""
Abordagem 1 - NLP Classico: matching por BM25.

Pipeline:
  1. Normaliza (preprocess.py) e tokeniza cada produto do catalogo.
  2. Constroi o indice BM25 (rank_bm25) sobre o catalogo.
  3. Para cada query: normaliza, tokeniza e busca os top-k produtos.

Conceito reaproveitado do projeto class_match (retrieval/retrieval_bm25.py),
porem reescrito de forma enxuta: sem indice em disco, sem banco de dados.
"""
from __future__ import annotations

from rank_bm25 import BM25Okapi

from data_utils import Product
from preprocess import tokenize


class BM25Matcher:
    def __init__(self, catalog: list[Product]):
        self.catalog = catalog
        self.product_ids = [p.product_id for p in catalog]
        # corpus tokenizado (nome + marca, ja normalizado)
        self.corpus_tokens = [tokenize(p.text) for p in catalog]
        self.bm25 = BM25Okapi(self.corpus_tokens)

    def search(self, query_text: str, k: int = 5) -> list[tuple[str, float]]:
        """Retorna top-k [(product_id, score)] ordenados por score desc."""
        query_tokens = tokenize(query_text)
        if not query_tokens:
            return []
        scores = self.bm25.get_scores(query_tokens)
        # indices ordenados por score desc
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        top = ranked[:k]
        return [(self.product_ids[i], float(scores[i])) for i in top]

    def predict(self, query_text: str, k: int = 5) -> list[str]:
        """Apenas a lista de product_ids do top-k."""
        return [pid for pid, _ in self.search(query_text, k)]
