# scripts/04_search.py
import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")  # для отримання повного abstract

ABSTRACT_PREVIEW = 200  # скільки символів анотації показувати


# ---------------------------------------------------------------------------
# Допоміжні функції
# ---------------------------------------------------------------------------

def encode_query(text: str) -> np.ndarray:
    """
    Кодує текстовий запит у вектор тією ж моделлю і з тією ж нормалізацією,
    що й статті у 02_embed.py. Запит — короткий текст, тому без [SEP].
    """
    return model.encode(text, normalize_embeddings=True, convert_to_numpy=True)


def row_index(vector_id: str) -> int:
    """'paper_42' -> 42: номер рядка в parquet, звідки беремо повний abstract."""
    return int(vector_id.split("_")[1])


def search(query: str, metadata_filter: dict | None = None, top_k: int = TOP_K):
    """Векторний пошук у Pinecone, за потреби — з фільтром за метаданими."""
    response = index.query(
        vector=encode_query(query).tolist(),
        top_k=top_k,
        include_metadata=True,
        filter=metadata_filter,
    )
    return response.matches


def print_matches(title: str, matches) -> None:
    print(f"\n{'=' * 90}\n{title}\n{'=' * 90}")
    if not matches:
        print("  (нічого не знайдено)")
        return
    for rank, match in enumerate(matches, start=1):
        meta = match.metadata
        # Повний abstract беремо з parquet, бо в Pinecone він обрізаний до 500 символів
        abstract = df.iloc[row_index(match.id)]["abstract"]
        print(f"{rank}. [{match.score:.4f}] {meta['title']}")
        # Pinecone зберігає числа як float (2025.0) — повертаємо до int для виводу
        print(f"   {meta['category']} | {int(meta['year'])} | arXiv:{meta['arxiv_id']}")
        print(f"   {abstract[:ABSTRACT_PREVIEW]}...")


def print_local_top(title: str, indices: np.ndarray, scores: np.ndarray) -> None:
    print(f"\n--- {title} ---")
    for rank, (i, score) in enumerate(zip(indices, scores), start=1):
        row = df.iloc[i]
        print(f"{rank}. [{score:.4f}] paper_{i} | {row['category']} | {row['year']} | {row['title'][:70]}")


# ---------------------------------------------------------------------------
# 3. Чистий семантичний пошук (лише схожість векторів, без фільтрів)
# ---------------------------------------------------------------------------

SEMANTIC_QUERY = "teaching machines to recognize objects in pictures"

semantic_matches = search(SEMANTIC_QUERY)
print_matches(f'ЧИСТИЙ СЕМАНТИЧНИЙ ПОШУК: "{SEMANTIC_QUERY}"', semantic_matches)


# ---------------------------------------------------------------------------
# 4. Пошук з фільтрацією за метаданими
# ---------------------------------------------------------------------------

RL_QUERY = "reinforcement learning agent learns a policy from rewards"

# "Останні 5 років" рахуємо від найновішого року в датасеті, щоб результат
# не залежав від дати запуску скрипту
latest_year = int(df["year"].max())
recent_from = latest_year - 4  # 5 років включно: напр. 2022–2026

# Приклад A: нові статті категорії cs.LG
filter_a = {
    "year": {"$gte": recent_from},
    "category": {"$eq": "cs.LG"},
}
matches_a = search(RL_QUERY, filter_a)
print_matches(
    f'ФІЛЬТР A: "{RL_QUERY}"\n  year >= {recent_from} AND category == cs.LG',
    matches_a,
)

# Приклад B: старіші статті (до 2015), будь-яка категорія
filter_b = {"year": {"$lt": 2015}}
matches_b = search(RL_QUERY, filter_b)
print_matches(
    f'ФІЛЬТР B: "{RL_QUERY}"\n  year < 2015, будь-яка категорія',
    matches_b,
)

# Той самий запит без фільтра — як точка відліку для порівняння
matches_none = search(RL_QUERY)
print_matches(f'БЕЗ ФІЛЬТРА (для порівняння): "{RL_QUERY}"', matches_none)

# Скільки кандидатів проходить кожен фільтр (рахуємо по parquet — ті самі дані)
count_a = ((df["year"] >= recent_from) & (df["category"] == "cs.LG")).sum()
count_b = (df["year"] < 2015).sum()
print(f"\nКандидатів у фільтрі A: {count_a}, у фільтрі B: {count_b}, всього статей: {len(df)}")

ids_a = {m.id for m in matches_a}
ids_b = {m.id for m in matches_b}
ids_none = {m.id for m in matches_none}
print(f"Спільних статей A і B: {len(ids_a & ids_b)}")
print(f"Спільних з видачею без фільтра: A — {len(ids_a & ids_none)}, B — {len(ids_b & ids_none)}")
print(f"Середній score: A — {np.mean([m.score for m in matches_a]):.4f}, "
      f"B — {np.mean([m.score for m in matches_b]):.4f}, "
      f"без фільтра — {np.mean([m.score for m in matches_none]):.4f}")


# ---------------------------------------------------------------------------
# 5. Порівняння метрик схожості на локальних ембеддингах
# ---------------------------------------------------------------------------

embeddings = np.load("embeddings/embeddings.npy")  # (10000, 768), нормалізовані
query_vec = encode_query(SEMANTIC_QUERY)            # (768,), нормалізований

print(f"\n{'=' * 90}\nПОРІВНЯННЯ МЕТРИК (локально): \"{SEMANTIC_QUERY}\"\n{'=' * 90}")
norms = np.linalg.norm(embeddings, axis=1)
print(f"Норми векторів корпусу: min={norms.min():.6f}, max={norms.max():.6f}; "
      f"норма запиту: {np.linalg.norm(query_vec):.6f}")

# Cosine similarity: (a·b) / (‖a‖·‖b‖) — більше = схожіше
cosine = embeddings @ query_vec / (norms * np.linalg.norm(query_vec))
# Dot product: a·b — більше = схожіше
dot = embeddings @ query_vec
# L2-distance: ‖a − b‖ — менше = схожіше
l2 = np.linalg.norm(embeddings - query_vec, axis=1)

top_cosine = np.argsort(-cosine)[:TOP_K]
top_dot = np.argsort(-dot)[:TOP_K]
top_l2 = np.argsort(l2)[:TOP_K]

print_local_top("Cosine similarity (↓ від найбільшої)", top_cosine, cosine[top_cosine])
print_local_top("Dot product (↓ від найбільшого)", top_dot, dot[top_dot])
print_local_top("L2-distance (↑ від найменшої)", top_l2, l2[top_l2])

print("\nПорівняння видачі:")
print(f"  cosine == dot (той самий порядок): {np.array_equal(top_cosine, top_dot)}")
print(f"  cosine == L2  (той самий порядок): {np.array_equal(top_cosine, top_l2)}")
# Для одиничних векторів: ‖a − b‖² = 2 − 2·cos(a, b)
max_err = np.abs(l2[top_cosine] ** 2 - (2 - 2 * cosine[top_cosine])).max()
print(f"  перевірка ‖a−b‖² = 2 − 2·cos: макс. похибка {max_err:.2e}")

# Звірка з Pinecone: його score для metric=cosine має збігатися з локальним cosine
pinecone_ids = [row_index(m.id) for m in semantic_matches]
pinecone_scores = np.array([m.score for m in semantic_matches])
print(f"\nPinecone top-{TOP_K} == локальний cosine top-{TOP_K}: "
      f"{pinecone_ids == top_cosine.tolist()}")
print(f"  макс. різниця score Pinecone vs локальний: "
      f"{np.abs(pinecone_scores - cosine[pinecone_ids]).max():.2e}")
