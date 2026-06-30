"""
Script de avaliacao do T2.

Carrega o catalogo e um conjunto de queries anotadas (val ou test),
roda as duas abordagens (BM25 e Embeddings), calcula P@1 / MRR@5 / R@5
e o tempo de execucao, e imprime a tabela comparativa + exemplos
qualitativos (acertos e erros).

Uso:
    python evaluate.py --queries data/queries_val.csv
    python evaluate.py --queries data/queries_test.csv --approach bm25
    python evaluate.py --queries data/queries_val.csv --examples 5

Use o conjunto de VALIDACAO durante o desenvolvimento e o de TESTE
apenas ao final, para as metricas definitivas.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from data_utils import DATA_DIR, Product, Query, load_catalog, load_queries
from metrics import NO_MATCH, evaluate


def _run_matcher(matcher, queries: list[Query], k: int) -> tuple[list[list[str]], float]:
    """Roda o matcher sobre todas as queries; retorna (predicoes, tempo_s)."""
    t0 = time.perf_counter()
    preds = [matcher.predict(q.text, k=k) for q in queries]
    elapsed = time.perf_counter() - t0
    return preds, elapsed


def _qualitative(
    queries: list[Query],
    preds: list[list[str]],
    products: list[Product],
    n: int,
) -> None:
    by_id = {p.product_id: p for p in products}
    hits, errors = [], []
    for q, pred in zip(queries, preds):
        top1 = pred[0] if pred else None
        (hits if top1 == q.matched_id else errors).append((q, pred))

    def show(title: str, items):
        print(f"\n  {title}:")
        for q, pred in items[:n]:
            gold = by_id.get(q.matched_id)
            top1 = by_id.get(pred[0]) if pred else None
            gold_s = gold.product_name if gold else q.matched_id
            top1_s = top1.product_name if top1 else "(vazio)"
            print(f"    query : {q.text!r}")
            print(f"    gold  : {gold_s!r}")
            print(f"    top1  : {top1_s!r}")
            print()

    show("Exemplos de ACERTOS", hits)
    show("Exemplos de ERROS", errors)


def run_approach(name: str, matcher, queries: list[Query], products, k, n_examples):
    golds = [q.matched_id for q in queries]
    preds, elapsed = _run_matcher(matcher, queries, k)
    result = evaluate(golds, preds, k=k)

    print(f"\n=== {name} ===")
    print(f"  {result}")
    print(f"  tempo: {elapsed:.2f}s para {len(queries)} queries "
          f"({elapsed / max(len(queries), 1) * 1000:.1f} ms/query)")
    if n_examples:
        _qualitative(queries, preds, products, n_examples)
    return result, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Avaliacao do matching de produtos (T2)")
    parser.add_argument("--catalog", default=str(DATA_DIR / "catalog.csv"))
    parser.add_argument("--queries", default=str(DATA_DIR / "queries_val.csv"))
    parser.add_argument("--approach", choices=["bm25", "embeddings", "both"], default="both")
    parser.add_argument("-k", type=int, default=5, help="tamanho do top-k (default 5)")
    parser.add_argument("--examples", type=int, default=3,
                        help="quantos exemplos qualitativos mostrar (0 para nenhum)")
    args = parser.parse_args()

    products = load_catalog(args.catalog)
    queries = load_queries(args.queries)
    print(f"Catalogo: {len(products)} produtos | Queries: {len(queries)} ({Path(args.queries).name})")

    no_match = sum(1 for q in queries if q.matched_id == NO_MATCH)
    if no_match:
        print(f"Queries NO_MATCH (sem produto no catalogo): {no_match}")

    results = {}

    if args.approach in ("bm25", "both"):
        from classic import BM25Matcher
        t = time.perf_counter()
        matcher = BM25Matcher(products)
        print(f"\n[BM25] indice construido em {time.perf_counter() - t:.2f}s")
        results["BM25 (TF-IDF/classico)"] = run_approach(
            "Abordagem 1 - BM25", matcher, queries, products, args.k, args.examples)

    if args.approach in ("embeddings", "both"):
        from deep import EmbeddingMatcher
        t = time.perf_counter()
        matcher = EmbeddingMatcher(products)
        print(f"\n[Embeddings] catalogo codificado em {time.perf_counter() - t:.2f}s")
        results["Embeddings (Deep Learning)"] = run_approach(
            "Abordagem 2 - Embeddings", matcher, queries, products, args.k, args.examples)

    # tabela comparativa
    if len(results) > 1:
        print("\n" + "=" * 78)
        print("TABELA COMPARATIVA")
        print("=" * 78)
        header = f"{'Abordagem':<28}{'P@1':>8}{'MRR@5':>8}{'R@5':>8}{'Tempo(s)':>12}"
        print(header)
        print("-" * len(header))
        for name, (res, elapsed) in results.items():
            print(f"{name:<28}{res.p_at_1:>8.3f}{res.mrr_at_5:>8.3f}"
                  f"{res.r_at_5:>8.3f}{elapsed:>12.2f}")


if __name__ == "__main__":
    main()
