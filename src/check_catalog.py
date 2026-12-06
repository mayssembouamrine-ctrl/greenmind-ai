import pandas as pd

cat = pd.read_csv("data/processed/models_catalog.csv")
q = cat.columns[7:]

print("Types :")
print(cat[q].dtypes.to_string())

print("\ncount / min / max :")
print(cat[q].describe().loc[["count", "min", "max"]].round(2).T.to_string())

print("\nDeepSeek R1 (Azure) :")
print(cat[cat["Model"] == "DeepSeek R1 (Azure)"][["Model", "ContextWindow"]].to_string())