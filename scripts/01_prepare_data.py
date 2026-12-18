# scripts/01_prepare_data.py
#
# Зміна відносно наданого скрипту: файл arXiv відсортований за ID (тобто за датою),
# тому перші 10 000 рядків — це лише статті квітня–червня 2007 року. На такій вибірці
# фільтри за роком і категорією з Частини 3 не працюють. Тут ми робимо рівномірну
# випадкову вибірку з усього файлу (reservoir sampling, фіксований seed —
# результат відтворюваний). Решта логіки обробки полів — як у наданому скрипті.
import json
import os
import random

import pandas as pd
from tqdm import tqdm

INPUT_FILE  = "arxiv-metadata-oai-snapshot.json"
OUTPUT_FILE = "data/arxiv_subset.parquet"
MAX_RECORDS = 10_000
# Беремо трохи більше кандидатів: частина може відсіятися (немає title/abstract)
SAMPLE_SIZE = MAX_RECORDS + 500
SEED = 42

os.makedirs("data", exist_ok=True)


def clean_text(text: str) -> str:
    """Прибирає переноси рядків і зайві пробіли: 'a\\n  b' -> 'a b'."""
    return " ".join(text.split())


def extract_year(paper: dict) -> int:
    """
    Беремо рік із першої версії статті — це дата публікації на arXiv.
    update_date — дата останнього оновлення, вона може бути на роки пізніше.
    Формат created: "Mon, 2 Apr 2007 19:18:42 GMT"
    """
    try:
        versions = paper.get("versions", [])
        if versions:
            created = versions[0]["created"]  # "Mon, 2 Apr 2007 19:18:42 GMT"
            # Рік стоїть на 4-й позиції після split по пробілу
            return int(created.split()[3])
    except (IndexError, ValueError, KeyError):
        pass
    # Запасний варіант: update_date у форматі "YYYY-MM-DD"
    return int(paper.get("update_date", "2000-01-01")[:4])


def format_authors(paper: dict) -> str:
    """
    authors_parsed — структурований список [["Прізвище", "Ініціали", ""]].
    Збираємо у читабельний рядок "Прізвище І., Прізвище І."
    Якщо authors_parsed відсутній — беремо сирий рядок authors.
    """
    parsed = paper.get("authors_parsed", [])
    if parsed:
        parts = []
        for entry in parsed[:10]:  # не більше 10 авторів
            last  = entry[0].strip() if len(entry) > 0 else ""
            first = entry[1].strip() if len(entry) > 1 else ""
            if last:
                parts.append(f"{last} {first}".strip())
        return ", ".join(parts)
    # Запасний варіант: сирий рядок авторів
    return clean_text(paper.get("authors", ""))


# 1. Reservoir sampling: один прохід по файлу, у пам'яті лише SAMPLE_SIZE рядків.
#    Кожен рядок файлу має однакову ймовірність потрапити у вибірку.
rng = random.Random(SEED)
reservoir = []
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for i, line in enumerate(tqdm(f, desc="Читаємо датасет", unit=" рядків")):
        if i < SAMPLE_SIZE:
            reservoir.append(line)
        else:
            j = rng.randint(0, i)
            if j < SAMPLE_SIZE:
                reservoir[j] = line

# 2. Парсимо тільки відібрані рядки
records = []
for line in reservoir:
    if len(records) >= MAX_RECORDS:
        break
    line = line.strip()
    if not line:
        continue
    paper = json.loads(line)

    abstract = clean_text(paper.get("abstract", ""))
    title    = clean_text(paper.get("title", ""))

    # Пропускаємо записи без анотації або заголовка
    if not abstract or not title:
        continue

    # categories може містити кілька категорій через пробіл: "cs.LG cs.AI"
    # Беремо першу як основну
    categories_raw = paper.get("categories", "unknown")
    primary_category = categories_raw.split()[0]

    records.append({
        "id":       paper["id"],
        "title":    title,
        "abstract": abstract,
        "authors":  format_authors(paper),
        "year":     extract_year(paper),
        "category": primary_category,
    })

# Сортуємо за arXiv ID, щоб порядок був стабільним і зрозумілим
df = pd.DataFrame(records).sort_values("id").reset_index(drop=True)

print(f"\nЗавантажено статей: {len(df)}")
print("\nРозподіл за категоріями (топ-10):")
print(df["category"].value_counts().head(10))
print("\nРозподіл за роками:")
print(df["year"].value_counts().sort_index())
print(f"\ncs.LG: {(df['category'] == 'cs.LG').sum()}, "
      f"усі cs.*: {df['category'].str.startswith('cs.').sum()}")
print("\nПриклад запису:")
print(df.iloc[0].to_dict())

df.to_parquet(OUTPUT_FILE, index=False)
print(f"\nЗбережено в {OUTPUT_FILE}")
