
import pandas as pd
from src.data_loader import load_clean_dataset

df = load_clean_dataset()

columns = [
    "Chatbot Arena",
    "HumanEval (Coding)",
    "AIME 2024 (Competition Math)",
    "Math 500 (Competition Math)",
    "MMLU-Pro (Reasoning & Knowledge)",
    "APEX-Agents-AA",
    "MedianTokens/s",
    "P75Tokens/s",
]

print("\n===== INSPECTION DES VALEURS =====")

for col in columns:

    # Nettoyer les espaces et remplacer -- par NaN
    cleaned = (
        df[col]
        .astype("string")
        .str.strip()
        .replace({"--": pd.NA, "": pd.NA})
    )

    # Retirer le symbole % puis convertir
    numeric = pd.to_numeric(
        cleaned.str.replace("%", "", regex=False),
        errors="coerce"
    )

    print(f"\n--- {col} ---")

    print("Valeurs originales :", df[col].count())
    print("Valeurs réellement disponibles :", numeric.count())
    print("Valeurs non numériques :", (
        cleaned.notna() & numeric.isna()
    ).sum())

    print("Valeurs uniques numériques :", numeric.nunique())

    print("\nStatistiques :")
    print(numeric.describe().round(2).to_string())
