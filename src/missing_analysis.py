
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
    "Artificial Analysis Intelligence Index",
]

# 1. Nombre de modèles ayant au moins une valeur disponible
print("\n===== DISPONIBILITE PAR MODELE =====")

for col in columns:
    available = df.groupby("Model")[col].count()
    models_with_data = (available > 0).sum()
    models_without_data = (available == 0).sum()

    print(f"\n{col}")
    print("Modèles avec données :", models_with_data)
    print("Modèles sans données :", models_without_data)

# 2. Vérifier les valeurs manquantes par modèle
print("\n===== EXEMPLE : HUMAN EVAL =====")

human_eval = df.groupby("Model")[
    "HumanEval (Coding)"
].agg(["count", "size"])

human_eval["missing_percentage"] = (
    (human_eval["size"] - human_eval["count"])
    / human_eval["size"] * 100
).round(2)

print(
    human_eval.sort_values(
        "missing_percentage", ascending=False
    ).head(15)
)

# 3. Vérifier les valeurs manquantes par date
print("\n===== DISPONIBILITE INTELLIGENCE INDEX =====")

print(
    df.groupby(df["SnapshotDate"].dt.year)[
        "Artificial Analysis Intelligence Index"
    ].agg(["count", "size"])
)
