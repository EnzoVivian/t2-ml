"""Carregamento dos CSVs do trabalho (catalogo e queries)."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass
class Product:
    product_id: str
    product_name: str
    brand_name: str

    @property
    def text(self) -> str:
        """Texto usado para indexar o produto (nome + marca)."""
        return f"{self.product_name} {self.brand_name}".strip()


@dataclass
class Query:
    text: str
    matched_id: str  # "" quando nao anotado


def load_catalog(path: str | Path = DATA_DIR / "catalog.csv") -> list[Product]:
    products: list[Product] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            products.append(
                Product(
                    product_id=str(row["product_id"]).strip(),
                    product_name=str(row.get("product_name", "")).strip(),
                    brand_name=str(row.get("brand_name", "")).strip(),
                )
            )
    return products


def load_queries(path: str | Path) -> list[Query]:
    queries: list[Query] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            queries.append(
                Query(
                    text=str(row.get("text", "")).strip(),
                    matched_id=str(row.get("matched_id", "") or "").strip(),
                )
            )
    return queries
