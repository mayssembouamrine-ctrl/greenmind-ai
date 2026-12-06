import csv
from io import StringIO
from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/raw/master_environmental_dataset.csv")
COLUMNS_DUMP = Path("data/processed/columns_list.txt")

KEY_COLUMNS = [
    "SnapshotDate",
    "Model",
    "Company",
    "length",
    "Query Length",
    "Artificial Analysis Intelligence Index",
    "MedianTokens/s",
    "First AnswerToken (s)",
    "Mean Combined Energy (Wh)",
    "Mean Combined Carbon (gCO2e)",
    "Mean Combined Water (Site & Source, mL)",
]

DEDUP_KEY = ["SnapshotDate", "Model", "length", "ContextWindow"]


def load_master_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Charge le CSV brut en réparant l'en-tête et les lignes entourées de guillemets."""
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        header_line = f.readline().strip()
        body_lines = f.read().splitlines()

    header_line = header_line.strip('"').replace('""', '"')
    columns = next(csv.reader([header_line]))

    fixed = 0
    cleaned = []
    for line in body_lines:
        if line.startswith('"'):
            line = line[1:]
            if line.endswith('"'):
                line = line[:-1]
            line = line.replace('""', '"')
            fixed += 1
        cleaned.append(line)
    print(f"[loader] lignes réparées (guillemets parasites) : {fixed}")

    df = pd.read_csv(StringIO("\n".join(cleaned)), header=None, names=columns, low_memory=False)
    df["SnapshotDate"] = pd.to_datetime(
        df["SnapshotDate"], format="%m/%d/%Y", errors="coerce"
    )
    return df


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Garde la dernière ligne du fichier pour chaque clé en conflit, et journalise."""
    before = len(df)
    out = df.drop_duplicates(subset=DEDUP_KEY, keep="last").reset_index(drop=True)
    print(f"[dedup] lignes retirées : {before - len(out)} (clé : {DEDUP_KEY})")
    return out


def load_clean_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Fonction à utiliser par tous les autres modules : chargement + dédoublonnage."""
    return deduplicate(load_master_dataset(path))


def check_key_columns(df: pd.DataFrame) -> list[str]:
    """Retourne la liste des colonnes clés introuvables."""
    return [c for c in KEY_COLUMNS if c not in df.columns]


if __name__ == "__main__":
    df = load_clean_dataset()

    print("Dimensions :", df.shape)
    print("Nombre de modèles :", df["Model"].nunique())

    missing = check_key_columns(df)
    print("\nColonnes clés manquantes :", missing if missing else "aucune")

    present = [c for c in KEY_COLUMNS if c in df.columns]
    print("\n% de valeurs manquantes (colonnes clés) :")
    print((df[present].isna().mean() * 100).round(1))

    print("\nPériode :", df["SnapshotDate"].min(), "->", df["SnapshotDate"].max())
    print("Dates illisibles :", df["SnapshotDate"].isna().sum())

    COLUMNS_DUMP.parent.mkdir(parents=True, exist_ok=True)
    COLUMNS_DUMP.write_text("\n".join(df.columns), encoding="utf-8")
    print(f"\nListe des {len(df.columns)} colonnes écrite dans : {COLUMNS_DUMP}")