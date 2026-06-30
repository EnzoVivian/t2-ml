"""
Menu interativo do T2 - Matching de Produtos.

Junta tudo em um so lugar: exploracao dos dados, busca interativa de
produtos (top-N) e avaliacao nos conjuntos de validacao/teste, para as
duas abordagens (BM25 e Embeddings).

Uso:
    python menu.py

Ao iniciar, carrega o catalogo e CONSTROI AS DUAS ABORDAGENS
(BM25 + Embeddings). A primeira carga dos embeddings baixa/carrega o
modelo e leva ~1-2 min; depois tudo fica rapido.
"""
from __future__ import annotations

import time

from data_utils import DATA_DIR, load_catalog, load_queries
from metrics import NO_MATCH, evaluate

VAL_PATH = DATA_DIR / "queries_val.csv"
TEST_PATH = DATA_DIR / "queries_test.csv"
QUERIES_PATH = DATA_DIR / "queries.csv"


# ---------------------------------------------------------------------------
# Helpers de entrada
# ---------------------------------------------------------------------------
def ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return "sair"


def ask_int(prompt: str, default: int) -> int:
    raw = ask(f"{prompt} [{default}]: ")
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        print("  valor invalido, usando o padrao.")
        return default


def pick_approach() -> str | None:
    """Pergunta qual abordagem usar. Retorna 'bm25', 'embeddings' ou None."""
    print("  1) BM25 (classico)")
    print("  2) Embeddings (deep learning)")
    c = ask("  abordagem> ")
    if c == "1":
        return "bm25"
    if c == "2":
        return "embeddings"
    print("  opcao invalida.")
    return None


# ---------------------------------------------------------------------------
# Acoes do menu
# ---------------------------------------------------------------------------
def show_results(matcher, by_id, text: str, n: int) -> None:
    results = matcher.search(text, k=n)
    if not results:
        print("  (nenhum resultado - texto ficou vazio apos a normalizacao)")
        return
    for rank, (pid, score) in enumerate(results, start=1):
        p = by_id.get(pid)
        name = p.product_name if p else "(produto nao encontrado)"
        brand = f" [{p.brand_name}]" if p and p.brand_name else ""
        print(f"  {rank:>2}. {score:7.3f}  {name}{brand}  (id={pid})")


def action_search(matchers: dict, by_id: dict) -> None:
    approach = pick_approach()
    if approach is None:
        return
    n = ask_int("Quantos candidatos mostrar", 10)
    matcher = matchers[approach]
    print(f'\nBusca interativa ({approach}). Digite um produto e ENTER. "sair" para voltar.\n')
    while True:
        text = ask("produto> ")
        if text.lower() in {"sair", "exit", "quit", "q"}:
            break
        if not text:
            continue
        show_results(matcher, by_id, text, n)
        print()


def _run_matcher(matcher, queries, k: int):
    t0 = time.perf_counter()
    preds = [matcher.predict(q.text, k=k) for q in queries]
    return preds, time.perf_counter() - t0


def _qualitative(queries, preds, by_id, n: int) -> None:
    hits, errors = [], []
    for q, pred in zip(queries, preds):
        top1 = pred[0] if pred else None
        (hits if top1 == q.matched_id else errors).append((q, pred))

    def show(title, items):
        print(f"\n  {title}:")
        if not items:
            print("    (nenhum)")
        for q, pred in items[:n]:
            gold = by_id.get(q.matched_id)
            top1 = by_id.get(pred[0]) if pred else None
            print(f"    query : {q.text!r}")
            print(f"    gold  : {gold.product_name if gold else q.matched_id!r}")
            print(f"    top1  : {top1.product_name if top1 else '(vazio)'!r}")
            print()

    show("Exemplos de ACERTOS", hits)
    show("Exemplos de ERROS", errors)


def action_evaluate(matchers: dict, by_id: dict, path, label: str) -> None:
    queries = load_queries(path)
    print(f"\nConjunto: {label} ({path.name}) - {len(queries)} queries")
    nm = sum(1 for q in queries if q.matched_id == NO_MATCH)
    if nm:
        print(f"Queries NO_MATCH: {nm}")

    which = ask("Avaliar qual? (1=BM25, 2=Embeddings, 3=ambas) [3]: ") or "3"
    chosen = {"1": ["bm25"], "2": ["embeddings"], "3": ["bm25", "embeddings"]}.get(which)
    if not chosen:
        print("  opcao invalida.")
        return
    n_examples = ask_int("Quantos exemplos qualitativos por abordagem", 3)

    golds = [q.matched_id for q in queries]
    table = []
    for approach in chosen:
        matcher = matchers[approach]
        preds, elapsed = _run_matcher(matcher, queries, k=5)
        res = evaluate(golds, preds, k=5)
        name = "BM25" if approach == "bm25" else "Embeddings"
        print(f"\n=== {name} ===")
        print(f"  {res}")
        print(f"  tempo: {elapsed:.2f}s ({elapsed/max(len(queries),1)*1000:.1f} ms/query)")
        if n_examples:
            _qualitative(queries, preds, by_id, n_examples)
        table.append((name, res, elapsed))

    if len(table) > 1:
        print("\n" + "=" * 70)
        print("TABELA COMPARATIVA")
        print("=" * 70)
        header = f"{'Abordagem':<16}{'P@1':>8}{'MRR@5':>8}{'R@5':>8}{'Tempo(s)':>12}"
        print(header)
        print("-" * len(header))
        for name, res, elapsed in table:
            print(f"{name:<16}{res.p_at_1:>8.3f}{res.mrr_at_5:>8.3f}"
                  f"{res.r_at_5:>8.3f}{elapsed:>12.2f}")


def action_explore(products) -> None:
    import re
    from collections import Counter
    from preprocess import normalize

    queries = load_queries(QUERIES_PATH)
    print(f"\nCatalogo : {len(products)} produtos")
    print(f"Queries  : {len(queries)} ({QUERIES_PATH.name})")

    brands = Counter(p.brand_name for p in products if p.brand_name)
    top = lambda c, k=15: ", ".join(f"{w}({n})" for w, n in c.most_common(k))
    print(f"\nMarcas distintas: {len(brands)}")
    print(f"Top marcas: {top(brands)}")

    raw, norm, lengths = Counter(), Counter(), []
    for q in queries:
        raw.update(re.findall(r"\S+", q.text.lower()))
        toks = normalize(q.text).split()
        norm.update(toks)
        lengths.append(len(toks))
    print(f"\nTokens crus mais frequentes:\n  {top(raw)}")
    print(f"\nTokens normalizados mais frequentes:\n  {top(norm)}")
    if lengths:
        lengths.sort()
        print(f"\nTamanho das queries (tokens): min={lengths[0]} "
              f"media={sum(lengths)/len(lengths):.1f} max={lengths[-1]}")


# ---------------------------------------------------------------------------
# Loop principal
# ---------------------------------------------------------------------------
MENU = """
==================== T2 - Matching de Produtos ====================
  1) Buscar produto (top-N interativo)
  2) Avaliar no conjunto de VALIDACAO
  3) Avaliar no conjunto de TESTE (use so no final!)
  4) Explorar os dados
  0) Sair
===================================================================
"""


def main() -> None:
    print("Carregando catalogo...")
    products = load_catalog()
    by_id = {p.product_id: p for p in products}
    print(f"  {len(products)} produtos.")

    print("Construindo BM25...")
    from classic import BM25Matcher
    t = time.perf_counter()
    bm25 = BM25Matcher(products)
    print(f"  pronto em {time.perf_counter()-t:.1f}s")

    print("Construindo Embeddings (pode demorar 1-2 min na 1a vez)...")
    from deep import EmbeddingMatcher
    t = time.perf_counter()
    emb = EmbeddingMatcher(products)
    print(f"  pronto em {time.perf_counter()-t:.1f}s")

    matchers = {"bm25": bm25, "embeddings": emb}

    while True:
        print(MENU)
        choice = ask("opcao> ")
        if choice in {"0", "sair", "exit", "quit", "q"}:
            print("Ate mais!")
            break
        elif choice == "1":
            action_search(matchers, by_id)
        elif choice == "2":
            action_evaluate(matchers, by_id, VAL_PATH, "VALIDACAO")
        elif choice == "3":
            action_evaluate(matchers, by_id, TEST_PATH, "TESTE")
        elif choice == "4":
            action_explore(products)
        else:
            print("Opcao invalida.")


if __name__ == "__main__":
    main()
