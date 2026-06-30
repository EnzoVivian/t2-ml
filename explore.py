"""
Etapa 1 - Exploracao dos dados.

Carrega catalog.csv e queries.csv e mostra:
  - tamanho dos conjuntos
  - marcas mais frequentes no catalogo
  - tokens/abreviacoes mais frequentes nas queries (antes e depois da
    normalizacao)
  - distribuicao do tamanho (em tokens) das queries
  - exemplos de queries que parecem desafiadoras (muito curtas ou com
    muito ruido de embalagem)

Uso:
    python explore.py
    python explore.py --queries data/queries_val.csv
"""
from __future__ import annotations

import argparse
import re
from collections import Counter

from data_utils import DATA_DIR, load_catalog, load_queries
from preprocess import normalize


def _top(counter: Counter, n: int = 15) -> str:
    return ", ".join(f"{w}({c})" for w, c in counter.most_common(n))


def main() -> None:
    parser = argparse.ArgumentParser(description="Exploracao dos dados (T2)")
    parser.add_argument("--catalog", default=str(DATA_DIR / "catalog.csv"))
    parser.add_argument("--queries", default=str(DATA_DIR / "queries.csv"))
    args = parser.parse_args()

    products = load_catalog(args.catalog)
    queries = load_queries(args.queries)

    print(f"Catalogo : {len(products)} produtos")
    print(f"Queries  : {len(queries)}")

    # marcas
    brands = Counter(p.brand_name for p in products if p.brand_name)
    print(f"\nMarcas distintas: {len(brands)}")
    print(f"Top marcas: {_top(brands)}")

    # tokens crus vs normalizados
    raw_tokens: Counter = Counter()
    norm_tokens: Counter = Counter()
    lengths = []
    for q in queries:
        raw = re.findall(r"\S+", q.text.lower())
        raw_tokens.update(raw)
        norm = normalize(q.text).split()
        norm_tokens.update(norm)
        lengths.append(len(norm))

    print(f"\nTokens crus mais frequentes nas queries:\n  {_top(raw_tokens)}")
    print(f"\nTokens normalizados mais frequentes:\n  {_top(norm_tokens)}")

    # distribuicao de tamanho
    if lengths:
        lengths.sort()
        avg = sum(lengths) / len(lengths)
        print(f"\nTamanho das queries (tokens normalizados): "
              f"min={lengths[0]} media={avg:.1f} max={lengths[-1]}")

    # casos desafiadores: queries curtas ou que ficam vazias apos normalizar
    print("\nQueries potencialmente desafiadoras (<=1 token apos normalizar):")
    shown = 0
    for q in queries:
        if len(normalize(q.text).split()) <= 1:
            print(f"  {q.text!r} -> {normalize(q.text)!r}")
            shown += 1
            if shown >= 10:
                break
    if shown == 0:
        print("  (nenhuma)")


if __name__ == "__main__":
    main()
