"""
Run this every time you edit disease_data.csv:   python check_data.py
It catches the usual mistakes (extra commas, empty cells, duplicates, crops the app cannot recognise).
"""
import sys

import pandas as pd

REQUIRED = [
    "crop", "disease", "cause_type", "symptoms", "favourable_conditions",
    "organic_cultural_remedy", "chemical_remedy", "prevention", "check_question",
]

try:
    df = pd.read_csv("disease_data.csv", dtype=str, keep_default_na=False)
except Exception as err:
    sys.exit(f"CSV is broken (usually an extra comma inside a cell; use ; instead): {err}")

missing = [c for c in REQUIRED if c not in df.columns]
if missing:
    sys.exit(f"Missing columns: {missing}")

problems = []
for i, row in df.iterrows():
    line = i + 2  # +1 for header, +1 because humans count from 1
    for col in REQUIRED:
        if not row[col].strip():
            problems.append(f"line {line} ({row['disease']}): '{col}' is empty")
    if len(row["symptoms"].split()) < 12:
        problems.append(f"line {line} ({row['disease']}): symptoms are very short, add more detail so search works")
    if row["crop"] != row["crop"].lower():
        problems.append(f"line {line}: crop name '{row['crop']}' must be lowercase")

for _, row in df[df.duplicated(["crop", "disease"], keep=False)].iterrows():
    problems.append(f"duplicate entry: {row['crop']} / {row['disease']}")

from app import ALIASES, CROP_LOCAL  # noqa: E402  (imported late so a broken CSV is reported first)

for crop in sorted(df["crop"].str.lower().unique()):
    if crop not in ALIASES:
        problems.append(f"crop '{crop}' is not in ALIASES in app.py, so Hindi/Odia names will not be recognised")
    if crop not in CROP_LOCAL:
        problems.append(f"crop '{crop}' is not in CROP_LOCAL in app.py, so it has no Hindi/Odia display name")

print(f"{len(df)} diseases across {df['crop'].nunique()} crops")
print(df["crop"].value_counts().to_string())
if problems:
    print("\nFix these:")
    for p in problems:
        print(" -", p)
    sys.exit(1)
print("\nAll checks passed.")
