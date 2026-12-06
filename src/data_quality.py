
import pandas as pd
from src.data_loader import load_clean_dataset


# 1. Charger le dataset
df = load_clean_dataset()

print("=" * 70)
print("ANALYSE DE LA QUALITE DES COLONNES")
print("=" * 70)

print("Dimensions :", df.shape)
print("Nombre de colonnes :", len(df.columns))


# 2. Construire un tableau de qualité
quality = pd.DataFrame({
    "Type": df.dtypes.astype(str),
    "Missing": df.isna().sum(),
    "Missing (%)": (df.isna().mean() * 100).round(2),
    "Available": df.notna().sum(),
    "Unique": df.nunique(),
})

# 3. Identifier les colonnes entièrement vides
quality["Completely Empty"] = quality["Missing"] == len(df)

# 4. Identifier les colonnes constantes
quality["Constant"] = (
    (quality["Unique"] <= 1)
    & (quality["Available"] > 0)
)

# 5. Trier par pourcentage de valeurs manquantes
quality = quality.sort_values(
    "Missing (%)",
    ascending=False
)

print("\n===== QUALITE DE TOUTES LES COLONNES =====")
print(quality.to_string())


# 6. Résumé général
print("\n===== RESUME =====")

print(
    "Colonnes entièrement vides :",
    quality["Completely Empty"].sum()
)

print(
    "Colonnes constantes :",
    quality["Constant"].sum()
)

print(
    "Colonnes avec valeurs manquantes :",
    (quality["Missing"] > 0).sum()
)

print(
    "Colonnes complètes :",
    (quality["Missing"] == 0).sum()
)


# 7. Sauvegarder les résultats
quality.to_csv(
    "data/processed/columns_quality.csv",
    index=True,
    index_label="Column"
)

print("\nRapport sauvegardé dans:")
print("data/processed/columns_quality.csv")
