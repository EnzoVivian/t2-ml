# Relatório — T2: Matching de Produtos

> Esboço a ser convertido em PDF para a entrega. Preencher os resultados
> numéricos após rodar `evaluate.py` nos CSVs reais (val e test).

## 1. Referencial Teórico

- **Normalização textual**: lowercasing, remoção de acentos/pontuação,
  remoção de stopwords e expansão de abreviações para reduzir a variação
  superficial entre query e catálogo.
- **BM25**: função de ranqueamento probabilística baseada em frequência de
  termos com saturação (parâmetro `k1`) e normalização por tamanho de
  documento (parâmetro `b`). Geralmente superior ao TF-IDF para textos
  curtos. (Robertson & Zaragoza, 2009.)
- **TF-IDF + similaridade de cosseno**: representação esparsa por frequência
  de termos ponderada por inverso de frequência no corpus; similaridade
  medida pelo cosseno do ângulo entre os vetores.
- **Embeddings semânticos**: vetores densos gerados por um modelo de
  linguagem (aqui, `intfloat/multilingual-e5-small`), que capturam
  similaridade de significado e não apenas de superfície. A família E5 usa
  os prefixos `query:` e `passage:`. (Wang et al., 2022 — Text Embeddings by
  Weakly-Supervised Contrastive Pre-training.)
- **Similaridade de cosseno** entre embeddings normalizados = produto interno.

## 2. Delimitação do Desenvolvimento

O grupo partiu de um projeto interno de matching de produtos
(`class_match`), um sistema de produção bem mais amplo (banco MySQL,
Qdrant, API de LLM, preços, imagens, fusão de retrievers). Para o T2,
**reaproveitamos apenas os conceitos diretamente relevantes** e
reescrevemos tudo de forma enxuta:

| Item | Origem | O que foi feito |
|---|---|---|
| Pipeline de normalização (`preprocess.py`) | inspirado no `TextNormalizer` do `class_match` | Reescrito e adaptado ao domínio de bebidas (ruído de embalagem `C/6`, `C/12`, `UND`; unidades `1L`→`1 litro`). |
| BM25 (`classic.py`) | conceito do `retrieval/retrieval_bm25.py` (usa `rank_bm25`) | Reescrito sem índice em disco nem banco de dados. |
| Embeddings (`deep.py`) | conceito do `semantic_store.py` (modelo E5, prefixos query/passage, cosseno) | Reescrito de forma local e enxuta. |
| Métricas, avaliação, exploração | — | **Implementados pelo grupo** do zero para o T2. |

Bibliotecas de terceiros: `rank-bm25`, `sentence-transformers`, `numpy`.

## 3. Metodologia

- **Pré-processamento** (igual para as duas abordagens): minúsculas, remoção
  de acentos e pontuação, remoção de stopwords PT, normalização de
  abreviações e remoção de termos de embalagem.
- **Abordagem 1 (BM25)**: indexa `product_name + brand_name` normalizados;
  para cada query, retorna o top-5 por score BM25.
- **Abordagem 2 (Embeddings)**: codifica catálogo e query com o modelo E5,
  similaridade de cosseno → top-5.
- **Avaliação**: parâmetros e decisões ajustados em `queries_val.csv`;
  métricas finais reportadas em `queries_test.csv` (usado só no fim).

## 4. Resultados e Análise

> Preencher após rodar nos CSVs reais.

| Abordagem | P@1 | MRR@5 | R@5 | Tempo (250 queries) | Custo | Complexidade |
|---|---|---|---|---|---|---|
| BM25 | ? | ? | ? | ? | Gratuito | Baixa |
| Embeddings | ? | ? | ? | ? | Gratuito (local) | Média |

- Exemplos de acertos / erros / casos ambíguos / NO_MATCH: usar a saída de
  `evaluate.py --examples N`.
- Discussão dos tradeoffs: simplicidade/velocidade do BM25 vs. capacidade
  semântica dos embeddings (sinônimos, erros ortográficos).

## 5. Conclusão, Melhorias e Dificuldades

- Aprendizados, dificuldades de pré-processamento, possíveis melhorias
  (fine-tuning, reranking com LLM sobre top-10, tratamento explícito de
  volume/embalagem, detecção de NO_MATCH por limiar de score).

## 6. Referências

- Robertson, S.; Zaragoza, H. (2009). *The Probabilistic Relevance
  Framework: BM25 and Beyond.*
- Wang, L. et al. (2022). *Text Embeddings by Weakly-Supervised Contrastive
  Pre-training* (E5).
- Documentação: scikit-learn (TF-IDF), rank-bm25, sentence-transformers.
