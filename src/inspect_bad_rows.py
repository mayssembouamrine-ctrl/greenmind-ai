from src.data_loader import load_master_dataset, DATA_PATH

df = load_master_dataset()
bad = df[df["SnapshotDate"].isna()]

print("Nombre de valeurs non vides, par ligne :")
print(bad.notna().sum(axis=1).to_string())

print("\nColonnes non vides dans ces lignes :")
filled = bad.notna().sum()
print(filled[filled > 0].to_string() if (filled > 0).any() else "aucune")

print("\nDates valides distinctes :", df["SnapshotDate"].nunique(), "(brief : 402)")
print("Doublons (date, modèle, length) :",
      df.duplicated(["SnapshotDate", "Model", "length"]).sum())

# Texte brut de ces lignes dans le fichier (ligne 0 = en-tête, donc ligne i + 1)
with open(DATA_PATH, "r", encoding="utf-8-sig", newline="") as f:
    lines = f.readlines()
print("\nTexte brut des 3 premières lignes problématiques :")
for i in bad.index[:3]:
    print(i, repr(lines[i + 1][:200]))