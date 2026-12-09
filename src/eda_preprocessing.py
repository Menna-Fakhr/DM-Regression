"""Member 4 - EDA & Data Preprocessing | Energy (Appliances) Consumption Prediction (Regression)
Usage: python task4_eda_preprocessing.py <path/to/energydata_complete.csv>"""
import sys, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "energydata_complete.csv")

# ---------- 1. Understand the data ----------
print("Shape:", df.shape)
print(df.describe().T[["mean", "std", "min", "max"]].round(2))
print("Target = 'Appliances' (energy use in Wh, every 10 min)")

# ---------- 2. Missing values & duplicates ----------
print("\nMissing values:", df.isna().sum().sum())
df = df.fillna(df.median(numeric_only=True))          # safety net (none missing here)
print("Duplicates:", df.duplicated().sum())
df = df.drop_duplicates()

# ---------- 3. Feature engineering + encoding ----------
# 'date' is the only non-numeric column -> turn it into numeric features
df["date"] = pd.to_datetime(df["date"])
df["hour"] = df["date"].dt.hour
df["weekday"] = df["date"].dt.weekday                 # 0=Mon .. 6=Sun
df["is_weekend"] = (df["weekday"] >= 5).astype(int)
df = df.drop(columns=["date", "rv1", "rv2"])          # rv1/rv2 are random noise columns

# ---------- 4. Outliers (IQR rule, capped not removed) ----------
q1, q3 = df["Appliances"].quantile([.25, .75])
low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
n_out = ((df["Appliances"] < low) | (df["Appliances"] > high)).sum()
print(f"\nOutliers in target: {n_out} ({n_out/len(df):.1%}) -> capped to [{low:.0f}, {high:.0f}]")
df["Appliances"] = df["Appliances"].clip(low, high)

# ---------- 5. EDA plots ----------
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
sns.histplot(df["Appliances"], bins=40, ax=ax[0]); ax[0].set_title("Target distribution (after capping)")
df.groupby("hour")["Appliances"].mean().plot(ax=ax[1], marker="o"); ax[1].set_title("Avg energy use by hour")
top = df.corr()["Appliances"].drop("Appliances").abs().sort_values(ascending=False).head(10).index
sns.heatmap(df[["Appliances", *top]].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax[2], annot_kws={"size": 7})
ax[2].set_title("Correlation: target vs top 10 features")
plt.tight_layout(); plt.savefig("eda_plots.png", dpi=130)

# ---------- 6. Train/Test split (80/20) + scaling ----------
X, y = df.drop(columns="Appliances"), df["Appliances"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
sc = StandardScaler().fit(X_tr)                        # fit on train only (no leakage)
X_tr_s = pd.DataFrame(sc.transform(X_tr), columns=X.columns, index=X_tr.index)
X_te_s = pd.DataFrame(sc.transform(X_te), columns=X.columns, index=X_te.index)

# ---------- 7. Save prepared dataset ----------
X_tr_s.assign(Appliances=y_tr).to_csv("train_prepared.csv", index=False)
X_te_s.assign(Appliances=y_te).to_csv("test_prepared.csv", index=False)
print(f"\nSaved train {X_tr_s.shape}, test {X_te_s.shape}, plus eda_plots.png")
