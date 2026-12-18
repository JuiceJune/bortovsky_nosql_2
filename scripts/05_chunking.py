# scripts/05_chunking.py
import os
import re
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")

N_PAPERS = 30         # скільки найдовших анотацій беремо
CHUNK_WORDS = 80      # розмір чанка (слів) для обох стратегій
OVERLAP_WORDS = 20    # перекриття для fixed-size
BATCH_SIZE = 100
TOP_K = 5
SNIPPET = 220         # скільки символів чанка показувати у видачі

# Додаємо заголовок статті до кожного чанка перед кодуванням ("title [SEP] chunk").
# Так чанк не втрачає контекст ("про яку статтю цей шматок") і формат входу
# збігається з тим, на якому навчалась specter2. У метадані зберігаємо лише сам чанк.
PREPEND_TITLE = True

INDEXES = {
    "fixed": "arxiv-chunks-fixed",
    "semantic": "arxiv-chunks-semantic",
}

TEST_QUERIES = [
    "helping blind people explore maps with sound and touch",
    "nearest neighbor search over encrypted vectors",
    "chemical abundances of old metal-poor stars in dwarf galaxies",
    "space debris clouds after satellite breakup",
]


# ---------------------------------------------------------------------------
# 1. 30 статей з найдовшими анотаціями
# ---------------------------------------------------------------------------
df["word_count"] = df["abstract"].str.split().str.len()
papers = df.nlargest(N_PAPERS, "word_count")
print(f"Вибрано {len(papers)} статей: від {papers['word_count'].min()} "
      f"до {papers['word_count'].max()} слів (медіана по всьому датасету — "
      f"{int(df['word_count'].median())})")


# ---------------------------------------------------------------------------
# 2. Дві стратегії chunking
# ---------------------------------------------------------------------------
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[$\\])")


def split_sentences(text: str) -> list[str]:
    """
    Просте розбиття на речення: крапка / ? / ! + пробіл + велика літера чи цифра.
    Не ідеальне (скорочення на кшталт "Fig. 2" можуть дати зайвий розріз),
    але для анотацій працює достатньо добре і не потребує додаткових бібліотек.
    """
    return [s.strip() for s in SENTENCE_END.split(text) if s.strip()]


def fixed_size_chunks(text: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[str]:
    """
    Fixed-size: вікно з `size` слів, що зсувається на (size - overlap) слів.
    Межі чанків не враховують речення — вони можуть розрізати речення навпіл.
    """
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):  # останнє вікно вже дійшло до кінця тексту
            break
    return chunks


def semantic_chunks(text: str, max_words: int = CHUNK_WORDS) -> list[str]:
    """
    Semantic: збираємо цілі речення в чанк, доки не перевищимо `max_words`.
    Речення ніколи не розрізаються. Якщо одне речення довше за ліміт —
    воно стає окремим (довшим) чанком.
    """
    chunks, current, current_len = [], [], 0
    for sentence in split_sentences(text):
        n = len(sentence.split())
        if current and current_len + n > max_words:
            chunks.append(" ".join(current))
            current, current_len = [], 0
        current.append(sentence)
        current_len += n
    if current:
        chunks.append(" ".join(current))
    return chunks


STRATEGIES = {
    "fixed": fixed_size_chunks,
    "semantic": semantic_chunks,
}


def ends_mid_sentence(chunk: str) -> bool:
    return not chunk.rstrip().endswith((".", "!", "?"))


def build_chunks(strategy: str) -> list[dict]:
    """Розбиває всі вибрані статті на чанки і формує записи з метаданими."""
    records = []
    for row_idx, paper in papers.iterrows():
        chunks = STRATEGIES[strategy](paper["abstract"])
        for n, chunk in enumerate(chunks):
            records.append({
                "id": f"paper_{row_idx}_chunk_{n}",
                "text": chunk,
                "metadata": {
                    "arxiv_id": paper["id"],
                    "title": paper["title"],
                    "text": chunk,
                    "chunk_index": n,
                    "total_chunks": len(chunks),
                    "word_count": len(chunk.split()),
                    "year": int(paper["year"]),
                    "category": paper["category"],
                },
            })
    return records


chunk_sets = {name: build_chunks(name) for name in STRATEGIES}

print(f"\n{'=' * 90}\nСТАТИСТИКА ЧАНКІВ (ліміт {CHUNK_WORDS} слів, overlap fixed = {OVERLAP_WORDS})\n{'=' * 90}")
for name, records in chunk_sets.items():
    sizes = np.array([r["metadata"]["word_count"] for r in records])
    cut = sum(ends_mid_sentence(r["text"]) for r in records)
    print(f"{name:<9} чанків: {len(records):>4} | на статтю: {len(records) / N_PAPERS:.1f} | "
          f"слів: min={sizes.min()}, mean={sizes.mean():.0f}, max={sizes.max()} | "
          f"закінчуються посеред речення: {cut} ({cut / len(records):.0%})")

# Приклад: одна й та сама анотація, порізана двома способами
example = papers.iloc[0]
print(f"\nПриклад розбиття: \"{example['title'][:80]}\"")
for name, func in STRATEGIES.items():
    print(f"\n  [{name}]")
    for n, chunk in enumerate(func(example["abstract"])[:3]):
        print(f"    #{n} ({len(chunk.split())} слів): ...{chunk[-90:]}")

# Як overlap впливає на кількість чанків і дублювання тексту
print(f"\n{'=' * 90}\nВПЛИВ OVERLAP НА FIXED-SIZE (розмір {CHUNK_WORDS} слів)\n{'=' * 90}")
total_words = papers["word_count"].sum()
for overlap in (0, 10, 20, 40, 60):
    chunks = [c for text in papers["abstract"] for c in fixed_size_chunks(text, CHUNK_WORDS, overlap)]
    stored_words = sum(len(c.split()) for c in chunks)
    print(f"  overlap={overlap:>2}: чанків {len(chunks):>4} | слів у чанках {stored_words:>5} "
          f"| дублювання +{stored_words / total_words - 1:.0%}")


# ---------------------------------------------------------------------------
# 3. Індекси в Pinecone
# ---------------------------------------------------------------------------
def ensure_index(name: str):
    if name not in pc.list_indexes().names():
        print(f"Створюємо індекс '{name}'...")
        try:
            pc.create_index(
                name=name,
                dimension=VECTOR_DIM,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
        except Exception as error:
            raise SystemExit(
                f"Не вдалося створити індекс '{name}': {error}\n"
                "Якщо досягнуто ліміту індексів безкоштовного тіру — видаліть зайвий "
                "індекс у консолі Pinecone і запустіть скрипт знову."
            )
        while not pc.describe_index(name).status["ready"]:
            time.sleep(1)
    return pc.Index(name)


# ---------------------------------------------------------------------------
# 4–5. Ембеддинги чанків і завантаження батчами
# ---------------------------------------------------------------------------
def embed_texts(records: list[dict]) -> np.ndarray:
    texts = [
        f"{r['metadata']['title']} [SEP] {r['text']}" if PREPEND_TITLE else r["text"]
        for r in records
    ]
    return model.encode(texts, batch_size=64, show_progress_bar=False,
                        normalize_embeddings=True, convert_to_numpy=True)


indexes = {}
for name, records in chunk_sets.items():
    index = ensure_index(INDEXES[name])
    embeddings = embed_texts(records)
    for start in tqdm(range(0, len(records), BATCH_SIZE), desc=f"Upsert {INDEXES[name]}"):
        batch = records[start:start + BATCH_SIZE]
        index.upsert(vectors=[
            {"id": r["id"], "values": embeddings[start + k].tolist(), "metadata": r["metadata"]}
            for k, r in enumerate(batch)
        ])
    # Статистика оновлюється із затримкою
    for _ in range(30):
        count = index.describe_index_stats().total_vector_count
        if count >= len(records):
            break
        time.sleep(2)
    print(f"Векторів в '{INDEXES[name]}': {count}")
    indexes[name] = index


# ---------------------------------------------------------------------------
# 6. Пошук по чанках
# ---------------------------------------------------------------------------
def search_chunks(index, query: str, top_k: int = TOP_K):
    query_vec = model.encode(query, normalize_embeddings=True, convert_to_numpy=True)
    return index.query(vector=query_vec.tolist(), top_k=top_k, include_metadata=True).matches


for query in TEST_QUERIES:
    print(f"\n{'#' * 90}\nЗАПИТ: \"{query}\"\n{'#' * 90}")
    for name, index in indexes.items():
        matches = search_chunks(index, query)
        print(f"\n--- {name} ({INDEXES[name]}) ---")
        for rank, match in enumerate(matches, start=1):
            meta = match.metadata
            print(f"{rank}. [{match.score:.4f}] {meta['title'][:75]}")
            print(f"   чанк {int(meta['chunk_index']) + 1}/{int(meta['total_chunks'])} "
                  f"({int(meta['word_count'])} слів): {meta['text'][:SNIPPET]}...")
        papers_in_top = {m.metadata["arxiv_id"] for m in matches}
        print(f"   → унікальних статей у топ-{TOP_K}: {len(papers_in_top)}")
