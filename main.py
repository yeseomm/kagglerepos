import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

# Загрузка данных

df = pd.read_csv("games.csv", encoding="utf-8")

# Очистка данных
df["Positive"] = pd.to_numeric(df["Positive"], errors="coerce").fillna(0).astype(int)
df["Negative"] = pd.to_numeric(df["Negative"], errors="coerce").fillna(0).astype(int)
df["Price"] = pd.to_numeric(df["Price"], errors="coerce").fillna(0)

df["total"] = df["Positive"] + df["Negative"]
df = df[df["total"] >= 10].copy()

df["rating"] = (df["Positive"] / df["total"] * 100).round(2)

print(f"Игр после очистки: {len(df)}")

# Статистика по жанрам 
df["Genres"] = df["Genres"].fillna("").str.split(",")
df_genres = df.explode("Genres")
df_genres["Genres"] = df_genres["Genres"].str.strip()

genre_stats = df_genres.groupby("Genres").agg(
    count=("rating", "count"),
    avg_price=("Price", lambda x: x[x > 0].mean())
).sort_values("count", ascending=False).head(12)

print("\nТоп-12 жанров:")
print(genre_stats)

# Корреляция 

# Все игры
corr_all, pval_all = pearsonr(df["Price"], df["rating"])
print(f"\nВсе игры - Pearson корреляция: {corr_all:.4f} (p-value: {pval_all:.4e})")

# Только платные
df_paid = df[df["Price"] > 0]
if len(df_paid) > 1:
    corr_paid, pval_paid = pearsonr(df_paid["Price"], df_paid["rating"])
    print(f"Платные игры - Pearson корреляция: {corr_paid:.4f} (p-value: {pval_paid:.4e})")

# Графики 

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# График 1: Количество игр по жанрам
ax = axes[0, 0]
ax.barh(genre_stats.index, genre_stats["count"], color="steelblue", alpha=0.8)
ax.invert_yaxis()
ax.set_xlabel("Количество игр")
ax.set_title("Топ-12 жанров по количеству игр", fontweight="bold")
ax.grid(axis="x", alpha=0.3)

# График 2: Средняя цена по жанрам
ax = axes[0, 1]
sorted_genres = genre_stats.sort_values("avg_price")
ax.barh(sorted_genres.index, sorted_genres["avg_price"], color="mediumseagreen", alpha=0.8)
ax.set_xlabel("Средняя цена ($)")
ax.set_title("Средняя цена по жанру (платные)", fontweight="bold")
ax.grid(axis="x", alpha=0.3)

# График 3: Корреляция - все игры
ax = axes[1, 0]
ax.scatter(df["Price"], df["rating"], alpha=0.5, s=20, color="steelblue")
z = np.polyfit(df["Price"], df["rating"], 1)
p = np.poly1d(z)
ax.plot(df["Price"], p(df["Price"]), "r--", alpha=0.8, label="Trend line")
ax.set_xlabel("Цена ($)")
ax.set_ylabel("Рейтинг (%)")
ax.set_title(f"Корреляция цены и рейтинга (все)\nPearson: {corr_all:.4f}", fontweight="bold")
ax.grid(alpha=0.3)
ax.legend()

# График 4: Корреляция - платные
ax = axes[1, 1]
ax.scatter(df_paid["Price"], df_paid["rating"], alpha=0.5, s=20, color="mediumseagreen")
z = np.polyfit(df_paid["Price"], df_paid["rating"], 1)
p = np.poly1d(z)
ax.plot(df_paid["Price"], p(df_paid["Price"]), "r--", alpha=0.8, label="Trend line")
ax.set_xlabel("Цена ($)")
ax.set_ylabel("Рейтинг (%)")
ax.set_title(f"Корреляция цены и рейтинга (платные)\nPearson: {corr_paid:.4f}", fontweight="bold")
ax.grid(alpha=0.3)
ax.legend()

plt.tight_layout()
plt.show()