===========================================================================
 T2 - Matching de Produtos (Aprendizado de Maquina)
===========================================================================

INTEGRANTES
-----------
- Nome Completo 1 - Matricula
- Nome Completo 2 - Matricula
(preencher com todos os integrantes - de 2 a 5)


VISAO GERAL
-----------
Sistema que identifica, a partir de um texto de consulta heterogeneo
(ex.: "COCA COLA 1L C/6"), o produto correspondente em um catalogo
normalizado. Duas abordagens sao implementadas e comparadas:

  Abordagem 1 - NLP Classico  : BM25 sobre os textos normalizados.
  Abordagem 2 - Deep Learning : embeddings semanticos densos
                                (Sentence-Transformers, multilingual-e5-small)
                                + similaridade de cosseno.

Ambas retornam o top-5 de produtos por query. As metricas sao P@1,
MRR@5 e R@5.


ESTRUTURA DOS ARQUIVOS
----------------------
Ha dois tipos de arquivo: os que voce RODA (pontos de entrada) e os
que sao USADOS por eles (modulos importados; voce nao roda direto).

  ARQUIVOS QUE VOCE RODA:
    menu.py       *** PRINCIPAL *** Menu interativo que junta tudo:
                  buscar produto (top-N), avaliar (val/test) e explorar.
    evaluate.py   Avaliacao via comando unico (nao-interativo), util
                  para reproduzir os numeros do relatorio.
    explore.py    Exploracao dos dados (Etapa 1) via comando unico.

  MODULOS USADOS PELOS OUTROS (voce nao roda direto):
    preprocess.py   Pre-processamento textual: normalize()/tokenize().
                    Chamado por classic.py e deep.py.
    data_utils.py   Carregamento dos CSVs: load_catalog()/load_queries().
    metrics.py      Calculo de P@1, MRR@5 e R@5.
    classic.py      Abordagem 1 - BM25Matcher.
    deep.py         Abordagem 2 - EmbeddingMatcher (embeddings semanticos).

  DADOS:
    data/           Coloque aqui catalog.csv, queries.csv,
                    queries_val.csv e queries_test.csv.

Fluxo: menu.py/evaluate.py constroem BM25Matcher (classic.py) e
EmbeddingMatcher (deep.py); ambos usam preprocess.py para limpar o
texto e data_utils.py para ler os CSVs; metrics.py compara as
predicoes com o gabarito.


INSTALACAO DAS DEPENDENCIAS
---------------------------
Requer Python 3.10+.

  python -m venv venv
  source venv/bin/activate        (Linux/Mac)
  venv\Scripts\activate           (Windows)
  pip install -r requirements.txt

Observacao: a Abordagem 2 baixa o modelo
"intfloat/multilingual-e5-small" (~470 MB) do Hugging Face Hub na
primeira execucao. Roda 100% localmente, NAO requer API key nem custo.


DADOS
-----
Copie os quatro CSVs fornecidos para a pasta data/:
  data/catalog.csv
  data/queries.csv
  data/queries_val.csv
  data/queries_test.csv


COMO REPRODUZIR OS RESULTADOS
-----------------------------
FORMA PRINCIPAL (recomendada) - menu interativo:

     python menu.py

   Ao iniciar, carrega o catalogo e constroi as DUAS abordagens
   (BM25 + Embeddings; a 1a carga dos embeddings leva ~1-2 min).
   Depois, escolha no menu:
     1) Buscar produto (top-N interativo)
     2) Avaliar no conjunto de VALIDACAO
     3) Avaliar no conjunto de TESTE (use so no final!)
     4) Explorar os dados

FORMA ALTERNATIVA - comandos diretos (uteis para o relatorio):

1) Exploracao dos dados:
     python explore.py

2) Avaliacao no conjunto de VALIDACAO (durante o desenvolvimento):
     python evaluate.py --queries data/queries_val.csv

3) Avaliacao final no conjunto de TESTE (apenas ao final):
     python evaluate.py --queries data/queries_test.csv

   Opcoes uteis do evaluate.py:
     --approach bm25         roda apenas a Abordagem 1
     --approach embeddings   roda apenas a Abordagem 2
     --approach both         roda as duas e imprime a tabela comparativa (default)
     -k 5                    tamanho do top-k (default 5)
     --examples 5            quantos exemplos qualitativos imprimir


SAIDA
-----
Tanto o menu.py quanto o evaluate.py imprimem, para cada abordagem:
  - P@1, MRR@5, R@5 e tempo de execucao;
  - exemplos qualitativos de acertos e erros;
e, ao final, a tabela comparativa entre as duas abordagens.
