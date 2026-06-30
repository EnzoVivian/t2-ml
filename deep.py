"""
Abordagem 2 - Deep Learning: matching por embeddings semanticos densos.

Pipeline:
  1. Gera embeddings dos produtos do catalogo com um modelo de linguagem
     (Sentence-Transformers, multilingual-e5-small).
  2. Para cada query, gera o embedding e calcula a similaridade de cosseno
     contra todos os produtos -> top-k.

Conceito reaproveitado do projeto class_match (semantic_store.py):
  - modelo intfloat/multilingual-e5-small (multilingue, leve, roda local)
  - prefixos "query:" e "passage:" exigidos pela familia e5
  - embeddings normalizados -> produto interno = cosseno

Roda 100% local, sem API key e sem custo.
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from data_utils import Product
from preprocess import normalize

MODEL_NAME = "intfloat/multilingual-e5-small"


class EmbeddingMatcher:
    def __init__(self, catalog: list[Product], model_name: str = MODEL_NAME):
        self.catalog = catalog
        self.product_ids = [p.product_id for p in catalog]
        self.model = SentenceTransformer(model_name)

        # e5 espera o prefixo "passage:" para documentos.
        # Normalizamos o texto antes para reduzir ruido de embalagem.
        passages = [f"passage: {normalize(p.text)}" for p in catalog]
        self.catalog_emb = self.model.encode(
            passages,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def search(self, query_text: str, k: int = 5) -> list[tuple[str, float]]:
        """Retorna top-k [(product_id, score_cosseno)]."""
        q = f"query: {normalize(query_text)}"
        q_emb = self.model.encode(
            q, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        # embeddings normalizados -> dot product = cosseno
        scores = self.catalog_emb @ q_emb
        ranked = np.argsort(-scores)[:k]
        return [(self.product_ids[i], float(scores[i])) for i in ranked]

    def predict(self, query_text: str, k: int = 5) -> list[str]:
        return [pid for pid, _ in self.search(query_text, k)]
