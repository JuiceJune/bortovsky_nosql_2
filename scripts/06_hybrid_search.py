# scripts/06_hybrid_search.py
import os
import math
import re
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10   # беремо ширше, щоб RRF міг переранжувати

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)

SHOW_K = 5     # скільки результатів показуємо
RRF_K = 60     # стандартне значення k у Reciprocal Rank Fusion

QUERIES = [
    # (запит, тип, регулярний вираз для грубої перевірки релевантності)
    ("BERT fine-tuning", "точний термін", r"\bBERT\b"),
    ("Yann LeCun convolutional networks", "ім'я автора", r"LeCun"),
    ("making computers understand human emotions from text", "перефразування",
     r"emotion|sentiment|affect"),
]

# Найпоширеніші англійські службові слова: вони є майже в кожному документі
# і лише додають шум у BM25
STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "for", "to", "from", "with",
    "by", "at", "as", "is", "are", "was", "were", "be", "been", "this", "that",
    "these", "those", "it", "its", "we", "our", "which", "can", "also", "than",
}


def tokenize(text: str) -> list[str]:
    """Нижній регістр, лише літери й цифри, без стоп-слів. 'fine-tuning' -> ['fine', 'tuning']."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


# ---------------------------------------------------------------------------
# 1. Локальний BM25-індекс за заголовками й анотаціями
# ---------------------------------------------------------------------------
corpus = (df["title"] + " " + df["abstract"]).tolist()
bm25 = BM25Okapi([tokenize(doc) for doc in corpus])

# Додатково: BM25 з авторами — щоб показати, що пошук за ім'ям автора залежить
# від того, які поля потрапили в індекс (див. другий запит)
bm25_with_authors = BM25Okapi([tokenize(f"{doc} {authors}")
                               for doc, authors in zip(corpus, df["authors"])])

print(f"BM25-індекс: {len(corpus)} документів (title + abstract)")


# ---------------------------------------------------------------------------
# 4. Функції пошуку. Кожна повертає список (row_index, score) від кращого до гіршого
# ---------------------------------------------------------------------------
def bm25_search(query: str, top_k: int = TOP_K, engine: BM25Okapi = bm25) -> list[tuple[int, float]]:
    scores = engine.get_scores(tokenize(query))
    top = np.argsort(-scores)[:top_k]
    # Документи з нульовим score не містять жодного слова запиту — це не збіг
    return [(int(i), float(scores[i])) for i in top if scores[i] > 0]


def vector_search(query: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
    query_vec = model.encode(query, normalize_embeddings=True, convert_to_numpy=True)
    matches = index.query(vector=query_vec.tolist(), top_k=top_k).matches
    # id у Pinecone — "paper_<номер рядка в parquet>"
    return [(int(m.id.split("_")[1]), float(m.score)) for m in matches]


# ---------------------------------------------------------------------------
# 3. Reciprocal Rank Fusion
# ---------------------------------------------------------------------------
def reciprocal_rank_fusion(ranked_lists: list[list[tuple[int, float]]], k: int = RRF_K,
                           top_k: int = SHOW_K) -> list[tuple[int, float]]:
    """
    RRF_score(d) = Σ 1 / (k + rank_i(d)), rank рахується з 1.
    Враховуються лише позиції, а не самі score: BM25 (0..∞) і cosine (0..1)
    мають різні шкали, і напряму їх складати не можна.
    """
    fused: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, (doc, _score) in enumerate(ranked, start=1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)[:top_k]


def hybrid_search(query: str, k: int = RRF_K) -> list[tuple[int, float]]:
    return reciprocal_rank_fusion([bm25_search(query), vector_search(query)], k=k)


# ---------------------------------------------------------------------------
# Вивід
# ---------------------------------------------------------------------------
def rank_of(doc: int, ranked: list[tuple[int, float]]) -> str:
    for rank, (d, _) in enumerate(ranked, start=1):
        if d == doc:
            return str(rank)
    return "—"


def print_results(title: str, results: list[tuple[int, float]], extra=None) -> None:
    print(f"\n--- {title} ---")
    if not results:
        print("  (нічого не знайдено)")
        return
    for rank, (doc, score) in enumerate(results[:SHOW_K], start=1):
        row = df.iloc[doc]
        suffix = f" | {extra(doc)}" if extra else ""
        print(f"{rank}. [{score:.4f}] {row['title'][:70]}")
        print(f"   {row['category']} | {row['year']} | {row['authors'][:60]}{suffix}")


def is_relevant(doc: int, pattern: str) -> bool:
    row = df.iloc[doc]
    return re.search(pattern, f"{row['title']} {row['abstract']} {row['authors']}", re.I) is not None


summary = []
for query, kind, pattern in QUERIES:
    print(f"\n{'#' * 90}\nЗАПИТ ({kind}): \"{query}\"\n{'#' * 90}")
    print(f"BM25-токени запиту: {tokenize(query)}")

    bm25_res = bm25_search(query)
    vec_res = vector_search(query)
    hybrid_res = reciprocal_rank_fusion([bm25_res, vec_res], k=RRF_K)

    print_results("BM25", bm25_res)
    print_results("Векторний пошук (Pinecone, cosine)", vec_res)
    print_results(
        f"Гібридний (RRF, k={RRF_K})", hybrid_res,
        extra=lambda d: f"ранг BM25: {rank_of(d, bm25_res)}, ранг вектор: {rank_of(d, vec_res)}",
    )

    # Документи гібридного топ-5, яких немає в топ-5 жодного окремого методу
    top5_bm25 = {d for d, _ in bm25_res[:SHOW_K]}
    top5_vec = {d for d, _ in vec_res[:SHOW_K]}
    new_in_hybrid = [d for d, _ in hybrid_res if d not in top5_bm25 | top5_vec]
    print(f"\nУ гібридному топ-{SHOW_K}, але не в топ-{SHOW_K} окремих методів: "
          f"{len(new_in_hybrid)}")
    for d in new_in_hybrid:
        print(f"   {df.iloc[d]['title'][:70]} "
              f"(BM25: {rank_of(d, bm25_res)}, вектор: {rank_of(d, vec_res)})")

    # k=60 vs k=1
    hybrid_k1 = reciprocal_rank_fusion([bm25_res, vec_res], k=1)
    print(f"\nRRF k=1 vs k={RRF_K}:")
    for k, res in ((1, hybrid_k1), (RRF_K, hybrid_res)):
        ranks = ", ".join(f"({rank_of(d, bm25_res)}/{rank_of(d, vec_res)})" for d, _ in res)
        scores = ", ".join(f"{s:.4f}" for _, s in res)
        print(f"   k={k:<3} ранги (BM25/вектор): {ranks}")
        print(f"         RRF-скори: {scores}")
    same = sum(a == b for (a, _), (b, _) in zip(hybrid_k1, hybrid_res))
    print(f"   Позицій, що збіглися: {same}/{SHOW_K}")

    # Пошук за автором: BM25 з полем authors
    if kind == "ім'я автора":
        print_results("BM25 + поле authors (додатково)", bm25_search(query, engine=bm25_with_authors))

    summary.append((query, {
        "BM25": bm25_res, "Вектор": vec_res, "Гібрид": hybrid_res,
    }, pattern))


# ---------------------------------------------------------------------------
# 6. Порівняльна таблиця: 3 запити × 3 методи
# ---------------------------------------------------------------------------
print(f"\n{'=' * 90}\nПОРІВНЯЛЬНА ТАБЛИЦЯ (скільки з топ-{SHOW_K} містять ключове слово запиту — "
      f"груба автоматична оцінка)\n{'=' * 90}")
print(f"{'Запит':<55}{'BM25':>8}{'Вектор':>9}{'Гібрид':>9}")
for query, results, pattern in summary:
    cells = []
    for method in ("BM25", "Вектор", "Гібрид"):
        top = results[method][:SHOW_K]
        cells.append(f"{sum(is_relevant(d, pattern) for d, _ in top)}/{SHOW_K}")
    print(f"{query[:53]:<55}{cells[0]:>8}{cells[1]:>9}{cells[2]:>9}")
print("\nКлючові слова: BERT | LeCun (в авторах) | emotion/sentiment/affect. "
      "Це лише підказка — релевантність варто оцінити, прочитавши назви вище.")
