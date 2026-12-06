
import pandas as pd
from pathlib import Path

from src.data_loader import load_clean_dataset


# ==================================================
# 1. CHARGEMENT DU DATASET
# ==================================================

df = load_clean_dataset()

total_rows = len(df)

print("\n========== RAPPORT DES VALEURS MANQUANTES ==========")
print(f"Nombre de lignes : {total_rows}")
print(f"Nombre de colonnes : {len(df.columns)}")


# ==================================================
# 2. ANALYSE DES VALEURS MANQUANTES
# ==================================================

report = []

for col in df.columns:

    # Valeurs réellement manquantes (NaN)
    is_missing = df[col].isna()

    # Valeurs placeholders : "--", "-" ou chaîne vide
    is_placeholder = (
        df[col]
        .astype("string")
        .str.strip()
        .isin(["--", "-", ""])
    )

    # Combiner les deux conditions sans double comptage
    total_missing = (is_missing | is_placeholder).sum()

    # Nombre de valeurs disponibles
    available = total_rows - total_missing

    # Pourcentage de valeurs manquantes
    missing_percent = (
        total_missing / total_rows * 100
        if total_rows > 0 else 0
    )

    # Nombre de valeurs uniques réellement disponibles
    unique = (
        df[col]
        .astype("string")
        .str.strip()
        .replace(["--", "-", ""], pd.NA)
        .nunique(dropna=True)
    )

    # Nombre de NaN et de placeholders séparément
    nan_count = is_missing.sum()
    placeholder_count = (is_placeholder & ~is_missing).sum()

    # ==================================================
    # 3. CLASSIFICATION DES COLONNES
    # ==================================================

    if available == 0:
        category = "Inexploitable"

    elif missing_percent == 0:
        category = "Complete"

    elif missing_percent <= 5:
        category = "Peu incomplete"

    elif missing_percent <= 50:
        category = "Moyennement incomplete"

    else:
        category = "Tres incomplete"

    # ==================================================
    # 4. ENREGISTREMENT DES RESULTATS
    # ==================================================

    report.append({
        "Column": col,
        "Data Type": str(df[col].dtype),
        "Total Rows": total_rows,
        "NaN Values": nan_count,
        "Placeholder Values": placeholder_count,
        "Total Missing": total_missing,
        "Missing Percentage": round(missing_percent, 2),
        "Available Values": available,
        "Unique Values": unique,
        "Category": category
    })


# ==================================================
# 5. CREATION DU DATAFRAME DU RAPPORT
# ==================================================

report_df = pd.DataFrame(report)

# Trier les colonnes du plus grand au plus petit taux
# de valeurs manquantes
report_df = report_df.sort_values(
    by="Missing Percentage",
    ascending=False
)


# ==================================================
# 6. AFFICHAGE DU RAPPORT
# ==================================================

pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print("\n========== RAPPORT DETAILLE ==========\n")
print(report_df.to_string(index=False))


# ==================================================
# 7. STATISTIQUES GENERALES
# ==================================================

print("\n========== STATISTIQUES GENERALES ==========")

print(
    "Colonnes complètement vides :",
    (report_df["Available Values"] == 0).sum()
)

print(
    "Colonnes complètes :",
    (report_df["Missing Percentage"] == 0).sum()
)

print(
    "Colonnes peu incomplètes :",
    (report_df["Category"] == "Peu incomplete").sum()
)

print(
    "Colonnes moyennement incomplètes :",
    (report_df["Category"] == "Moyennement incomplete").sum()
)

print(
    "Colonnes très incomplètes :",
    (report_df["Category"] == "Tres incomplete").sum()
)


# ==================================================
# 8. EXPORTATION DU RAPPORT
# ==================================================

output_path = Path("data/processed/missing_report.csv")

# Créer le dossier s'il n'existe pas
output_path.parent.mkdir(parents=True, exist_ok=True)

report_df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n========== EXPORTATION ==========")
print(f"Rapport sauvegarde dans : {output_path}")
