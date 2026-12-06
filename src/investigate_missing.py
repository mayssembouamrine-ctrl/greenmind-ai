
import pandas as pd
from src.data_loader import load_clean_dataset

df = load_clean_dataset()

# Nettoyage temporaire des colonnes
columns = [
    "Chatbot Arena",
    "APEX-Agents-AA",
    "MedianTokens/s",
    "P75Tokens/s"
]

for col in columns:
    df[col] = (
        df[col]
        .astype("string")
        .str.strip()
        .replace({"--": pd.NA, "": pd.NA})
    )

print("\n===== 1. APEX-AGENTS-AA =====")

apex = df[df["APEX-Agents-AA"].notna()]

print("Nombre de lignes :", len(apex))
print("\nRépartition par modèle :")

print(
    apex.groupby("Model")["APEX-Agents-AA"]
    .agg(["count", "nunique"])
    .sort_values("count", ascending=False)
    .to_string()
)

print("\n===== 2. VALEURS NON NUMERIQUES =====")

for col in ["MedianTokens/s", "P75Tokens/s"]:

    numeric = pd.to_numeric(df[col], errors="coerce")

    invalid = df[df[col].notna() & numeric.isna()]

    print(f"\n{col}")
    print("Nombre de valeurs invalides :", len(invalid))

    print(invalid[["Model", col]].to_string(index=False))


print("\n===== 3. CHATBOT ARENA =====")

print("Valeurs uniques :")
print(df["Chatbot Arena"].value_counts(dropna=False).to_string())

print("\nNombre de valeurs réellement disponibles :",
      df["Chatbot Arena"].notna().sum())
