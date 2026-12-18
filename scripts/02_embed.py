# scripts/02_embed.py
import os

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

INPUT_FILE = "data/arxiv_subset.parquet"
OUTPUT_DIR = "embeddings"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "embeddings.npy")
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64

# 1. Завантажуємо датасет
df = pd.read_parquet(INPUT_FILE)
print(f"Завантажено записів: {len(df)}")

# 2. Готуємо тексти у форматі, на якому навчалась модель: title [SEP] abstract
# Порядок рядків не змінюємо: i-й вектор відповідає i-му рядку parquet
texts = [f"{title} [SEP] {abstract}" for title, abstract in zip(df["title"], df["abstract"])]

# 3. Завантажуємо модель
model = SentenceTransformer(MODEL_NAME)

# Скільки текстів довші за ліміт моделі (їх хвіст буде обрізано)
token_lengths = [len(ids) for ids in model.tokenizer(texts)["input_ids"]]
too_long = sum(length > model.max_seq_length for length in token_lengths)
print(f"Ліміт моделі: {model.max_seq_length} токенів")
print(f"Текстів, довших за ліміт (будуть обрізані): {too_long} з {len(texts)}")

# 4. Кодуємо батчами, з прогресом і нормалізацією
embeddings = model.encode(
    texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True,
)

# 5. Вивід статистики
print(f"\nОброблено текстів: {embeddings.shape[0]}")
print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
print(f"Норма першого ембеддингу: {np.linalg.norm(embeddings[0]):.6f}")

# 6–7. Створюємо директорію (якщо її немає) і зберігаємо
os.makedirs(OUTPUT_DIR, exist_ok=True)
np.save(OUTPUT_FILE, embeddings)
print(f"\nЗбережено в {OUTPUT_FILE}")
