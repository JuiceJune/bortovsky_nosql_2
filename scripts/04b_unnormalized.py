# scripts/04b_unnormalized.py
#
# Додатковий експеримент до Частини 3, питання «Що сталося б, якби ембеддинги
# не були нормалізовані?». Pinecone не потрібен — усе рахується локально.
#
# 1. Кодуємо ті самі 10 000 текстів БЕЗ нормалізації -> embeddings/embeddings_raw.npy
#    (основний embeddings.npy не чіпаємо: на ньому тримається індекс у Pinecone).
#    Якщо файл уже є — просто завантажуємо, щоб не кодувати повторно.
# 2. Дивимось, наскільки різняться довжини (норми) векторів і з чим це пов'язано.
# 3. Для кількох запитів порівнюємо топ-5 за cosine, dot product і L2.
import os

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL_NAME = "allenai/specter2_base"
INPUT_FILE = "data/arxiv_subset.parquet"
NORMALIZED_FILE = "embeddings/embeddings.npy"
RAW_FILE = "embeddings/embeddings_raw.npy"
BATCH_SIZE = 64
TOP_K = 5

QUERIES = [
    "teaching machines to recognize objects in pictures",
    "reinforcement learning agent learns a policy from rewards",
    "dark matter distribution in galaxy clusters",
]

df = pd.read_parquet(INPUT_FILE)
model = SentenceTransformer(MODEL_NAME)

# ---------------------------------------------------------------------------
# 1. Ненормалізовані ембеддинги
# ---------------------------------------------------------------------------
if os.path.exists(RAW_FILE):
    raw = np.load(RAW_FILE)
    print(f"Завантажено готові ненормалізовані ембеддинги з {RAW_FILE}")
else:
    texts = [f"{t} [SEP] {a}" for t, a in zip(df["title"], df["abstract"])]
    raw = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=False,  # єдина відмінність від 02_embed.py
        convert_to_numpy=True,
    )
    os.makedirs(os.path.dirname(RAW_FILE), exist_ok=True)
    np.save(RAW_FILE, raw)
    print(f"Збережено в {RAW_FILE}")

normalized = np.load(NORMALIZED_FILE)
assert raw.shape == normalized.shape, "Файли ембеддингів мають різну форму"

# ---------------------------------------------------------------------------
# 2. Норми векторів
# ---------------------------------------------------------------------------
norms = np.linalg.norm(raw, axis=1)
print(f"\n{'=' * 90}\nНОРМИ НЕНОРМАЛІЗОВАНИХ ВЕКТОРІВ\n{'=' * 90}")
print(f"min={norms.min():.3f}  max={norms.max():.3f}  "
      f"mean={norms.mean():.3f}  std={norms.std():.3f}  "
      f"max/min={norms.max() / norms.min():.2f}x")

# Чи пов'язана норма з довжиною тексту?
word_counts = (df["title"] + " " + df["abstract"]).str.split().str.len().to_numpy()
corr = np.corrcoef(norms, word_counts)[0, 1]
print(f"Кореляція норми з довжиною тексту (слів): {corr:+.3f}")

# Напрям вектора після нормалізації має збігатися з нашим основним файлом
direction_diff = np.abs(raw / norms[:, None] - normalized).max()
print(f"raw / ‖raw‖ vs embeddings.npy: макс. різниця {direction_diff:.2e} "
      f"(той самий напрям — нормалізація змінює лише довжину)")

order = np.argsort(norms)
print("\nНайкоротші вектори:")
for i in order[:3]:
    print(f"  ‖v‖={norms[i]:.3f} | {word_counts[i]:>3} слів | {df.iloc[i]['title'][:70]}")
print("Найдовші вектори:")
for i in order[-3:][::-1]:
    print(f"  ‖v‖={norms[i]:.3f} | {word_counts[i]:>3} слів | {df.iloc[i]['title'][:70]}")


# ---------------------------------------------------------------------------
# 3. Порівняння метрик на ненормалізованих векторах
# ---------------------------------------------------------------------------
def print_top(title: str, indices: np.ndarray, scores: np.ndarray) -> None:
    print(f"\n--- {title} ---")
    for rank, (i, score) in enumerate(zip(indices, scores), start=1):
        row = df.iloc[i]
        print(f"{rank}. [{score:8.4f}] ‖v‖={norms[i]:.3f} | {row['category']:<12} | {row['title'][:60]}")


summary = []
for query in QUERIES:
    q = model.encode(query, normalize_embeddings=False, convert_to_numpy=True)

    cosine = raw @ q / (norms * np.linalg.norm(q))
    dot = raw @ q
    l2 = np.linalg.norm(raw - q, axis=1)

    top_cos = np.argsort(-cosine)[:TOP_K]
    top_dot = np.argsort(-dot)[:TOP_K]
    top_l2 = np.argsort(l2)[:TOP_K]

    print(f"\n{'=' * 90}\nЗАПИТ: \"{query}\"  (‖q‖={np.linalg.norm(q):.3f})\n{'=' * 90}")
    print_top("Cosine similarity", top_cos, cosine[top_cos])
    print_top("Dot product", top_dot, dot[top_dot])
    print_top("L2-distance", top_l2, l2[top_l2])

    same_dot = len(set(top_cos) & set(top_dot))
    same_l2 = len(set(top_cos) & set(top_l2))
    print(f"\nСпільних з cosine: dot — {same_dot}/{TOP_K}, L2 — {same_l2}/{TOP_K}")
    print(f"Середня норма в топі: cosine — {norms[top_cos].mean():.3f}, "
          f"dot — {norms[top_dot].mean():.3f}, L2 — {norms[top_l2].mean():.3f} "
          f"(середня по корпусу — {norms.mean():.3f})")
    summary.append((query, same_dot, same_l2))

print(f"\n{'=' * 90}\nПІДСУМОК (скільки статей з топ-{TOP_K} cosine збереглось)\n{'=' * 90}")
for query, same_dot, same_l2 in summary:
    print(f"  dot {same_dot}/{TOP_K} | L2 {same_l2}/{TOP_K} | {query}")
