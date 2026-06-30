 T2 - Aprendizado de Maquina

INTEGRANTES:
Enzo Vivian
Guilherme Tavares
Gustavo Teixeira
Leonardo Chiao
Rafael Vaccaro

VISAO GERAL:
Sistema que identifica, a partir de um texto de consulta heterogeneo
(ex.: "COCA COLA 1L C/6"), o produto correspondente em um catalogo
normalizado. Duas abordagens sao implementadas e comparadas:

  Abordagem 1 - NLP Classico  : BM25 sobre os textos normalizados.
  Abordagem 2 - Deep Learning : embeddings semanticos densos 
  (Sentence-Transformers, multilingual-e5-small) 
  + similaridade de cosseno.

Ambas retornam o top-5 de produtos por query. As metricas sao P@1, MRR@5 e R@5.

ESTRUTURA DOS ARQUIVOS:
    menu.py       Menu interativo que junta tudo: buscar produto (top-N), avaliar (val/test) e explorar.
    
    evaluate.py   Avaliacao para reproduzir os numeros do relatorio.

    explore.py    Exploracao dos dados.

    preprocess.py   Pre-processamento textual: normalize()/tokenize().

    data_utils.py   Carregamento dos CSVs: load_catalog()/load_queries().
    
    metrics.py      Calculo de P@1, MRR@5 e R@5.
    
    classic.py      Abordagem 1 - BM25Matcher.
    
    deep.py         Abordagem 2 - EmbeddingMatcher (embeddings semanticos).

  DADOS:
    data/           catalog.csv, queries.csv, queries_val.csv e queries_test.csv.

Fluxo: menu.py/evaluate.py constroem BM25Matcher (classic.py) e
EmbeddingMatcher (deep.py); ambos usam preprocess.py para limpar o
texto e data_utils.py para ler os CSVs; metrics.py compara as
predicoes com o gabarito.


INSTALACAO DAS DEPENDENCIAS:
Requer Python 3.10+.

  python -m venv venv
  source venv/bin/activate        (Linux/Mac)
  venv\Scripts\activate           (Windows)
  pip install -r requirements.txt

DADOS:
Copie os quatro CSVs fornecidos para a pasta data/:
  data/catalog.csv
  data/queries.csv
  data/queries_val.csv
  data/queries_test.csv


COMO REPRODUZIR OS RESULTADOS:
FORMA PRINCIPAL (recomendada) - menu interativo:

     python menu.py

   Ao iniciar, carrega o catalogo e constroi as DUAS abordagens
   (BM25 + Embeddings; a 1a carga dos embeddings leva ~1-2 min).
   Depois, escolha no menu:
     1) Buscar produto (top-N interativo)
     2) Avaliar no conjunto de VALIDACAO
     3) Avaliar no conjunto de TESTE (use so no final!)
     4) Explorar os dados

FORMA ALTERNATIVA:

1) Exploracao dos dados:
     python explore.py

2) Avaliacao no conjunto de VALIDACAO:
     python evaluate.py --queries data/queries_val.csv

3) Avaliacao final no conjunto de TESTE:
     python evaluate.py --queries data/queries_test.csv

   Opcoes uteis do evaluate.py:
     --approach bm25         roda apenas a Abordagem 1
     --approach embeddings   roda apenas a Abordagem 2
     --approach both         roda as duas e imprime a tabela comparativa (default)
     -k 5                    tamanho do top-k (default 5)
     --examples 5            quantos exemplos qualitativos imprimir