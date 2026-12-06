from pathlib import Path
import csv

path = Path("data/raw/master_environmental_dataset.csv")

with open(path, "r", encoding="utf-8-sig", newline="") as f:
    header = f.readline().strip().strip('"')
    first_data = f.readline()

n_header = len(header.split(","))
n_data = len(next(csv.reader([first_data])))
print("Champs dans l'en-tête (split sur ',') :", n_header)
print("Champs dans une ligne de données      :", n_data)

# Colonnes dont le nom contient une parenthèse ouverte sans fermeture
parts = header.split(",")
print("\nFragments suspects (parenthèse non fermée ou fermée seule) :")
for i, p in enumerate(parts):
    if p.count("(") != p.count(")"):
        print(i, repr(p))