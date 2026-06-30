"""
Pre-processamento textual para o matching de produtos (T2).

Adaptado do TextNormalizer do projeto class_match (normalization.py),
simplificado e ajustado para o dominio de bebidas/alimentos do enunciado.

Etapas (conforme recomendado no enunciado):
  - minusculas
  - remocao de acentos
  - normalizacao de abreviacoes (ml, l -> litro, lt -> lata, etc.)
  - remocao de ruido de embalagem (c/6, c/12, und, cx, fardo, ...)
  - remocao de pontuacao
  - remocao de stopwords em portugues
"""
from __future__ import annotations

import re
import unicodedata

STOPWORDS = {
    "a", "o", "as", "os", "um", "uma", "uns", "umas",
    "de", "do", "da", "dos", "das", "e", "ou",
    "com", "sem", "por", "para", "pra", "em", "no", "na", "nos", "nas",
    "ao", "aos", "que", "se",
}

ABBREVIATIONS = {
    "s/acucar": " zero acucar ",
    "refri": "refrigerante",
    "refrig": "refrigerante",
    "cerv": "cerveja",
    "energ": "energetico",
}

PACK_TOKEN_RE = re.compile(
    r"(?<![a-z0-9])("
    r"c/\s*\d+|"
    r"c\d+|"
    r"cx\d*|caixa|"
    r"fardo|fd\d*|"
    r"pack|pct|pacote|"
    r"und|unid|unidade|un|"
    r"display|dp"
    r")(?![a-z0-9])"
)


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _expand_units(text: str) -> str:
    """Separa numero+unidade e padroniza litros/ml.

    1l    -> 1 litro
    2l    -> 2 litro
    350ml -> 350 ml
    473ml -> 473 ml
    """
    text = re.sub(r"(\d)\s*(ml|l|g|kg|mg)\b", r"\1 \2", text)
    text = re.sub(r"\b(\d+)\s+l\b", r"\1 litro", text)
    text = re.sub(r"\blitros\b", "litro", text)
    return text


def normalize(text: str) -> str:
    """Normaliza um texto (query ou nome de produto) para o matching."""
    text = (text or "").lower()
    text = _strip_accents(text)

    text = PACK_TOKEN_RE.sub(" ", text)

    for src, dst in ABBREVIATIONS.items():
        text = text.replace(src, f" {dst} ")

    text = re.sub(r"\bs/\s*", " sem ", text)
    text = re.sub(r"\bc/\s*", " com ", text)

    text = _expand_units(text)

    text = re.sub(r"[^a-z0-9\s]", " ", text)

    tokens = [t for t in text.split() if t and t not in STOPWORDS]

    return " ".join(tokens)


def tokenize(text: str) -> list[str]:
    """Normaliza e retorna a lista de tokens (usado pelo BM25)."""
    return normalize(text).split()


if __name__ == "__main__":
    exemplos = [
        "COCA COLA 1L C/6",
        "SKOL LATA 350ml C/12",
        "FANTA LARANJA 2L C/6",
        "MONSTER BRANCO S/ACUCAR C/6 UNID",
    ]
    for ex in exemplos:
        print(f"{ex!r:45} -> {normalize(ex)!r}")
