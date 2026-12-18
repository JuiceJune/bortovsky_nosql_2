# scripts/03_load_to_pinecone.py
import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200   # Pinecone рекомендує батчі до 200 векторів

# Ініціалізація клієнта
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# Створюємо індекс (якщо не існує)
if INDEX_NAME not in pc.list_indexes().names():
    print(f"Створюємо індекс '{INDEX_NAME}'...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        # Вектори нормалізовані, тому cosine == dot product (див. README)
        metric="cosine",
        # Безкоштовний тір Starter підтримує лише serverless у AWS us-east-1
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    # Чекаємо, поки індекс стане готовим до запису
    while not pc.describe_index(INDEX_NAME).status["ready"]:
        time.sleep(1)
else:
    print(f"Індекс '{INDEX_NAME}' уже існує, використовуємо його")

index = pc.Index(INDEX_NAME)

# Завантажуємо дані
df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)

# i-й рядок parquet відповідає i-му вектору — перевіряємо, що файли узгоджені
assert len(df) == len(embeddings), (
    f"Кількість статей ({len(df)}) не збігається з кількістю векторів ({len(embeddings)})"
)
assert embeddings.shape[1] == VECTOR_DIM, (
    f"Розмірність векторів {embeddings.shape[1]}, а індекс очікує {VECTOR_DIM}"
)
print(f"Статей: {len(df)}, векторів: {embeddings.shape}")


def build_vector(i: int, row) -> dict:
    """Формує один запис для Pinecone: id, вектор і метадані."""
    return {
        "id": f"paper_{i}",
        "values": embeddings[i].tolist(),
        "metadata": {
            "arxiv_id": str(row.id),
            "title": row.title,
            # Pinecone обмежує метадані 40 KB на вектор — повний текст лишається в parquet
            "abstract": row.abstract[:500],
            "authors": row.authors[:200],
            # int() — перетворюємо numpy.int64 на звичайний int, інакше фільтр $gte/$lt не спрацює
            "year": int(row.year),
            "category": row.category,
        },
    }


# Завантажуємо батчами з прогресом
total_batches = (len(df) + BATCH_SIZE - 1) // BATCH_SIZE
for start in tqdm(range(0, len(df), BATCH_SIZE), total=total_batches, desc="Upsert у Pinecone"):
    batch = df.iloc[start:start + BATCH_SIZE]
    vectors = [build_vector(start + offset, row) for offset, row in enumerate(batch.itertuples(index=False))]
    index.upsert(vectors=vectors)

# Статистика оновлюється із затримкою — чекаємо, поки підтягнуться всі вектори
expected = len(df)
for _ in range(30):
    total = index.describe_index_stats().total_vector_count
    if total >= expected:
        break
    time.sleep(2)

print(f"\nВекторів в індексі '{INDEX_NAME}': {total}")
