from pathlib import Path
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
CHARTS_DIR = BASE_DIR / "charts"
CSV_PATH = BASE_DIR / "titanic.csv"


def main() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    # Task 1: Load once and immediately save raw offline fallback CSV
    df = sns.load_dataset("titanic")
    df.to_csv(CSV_PATH, index=False)

    print("=== TASK 1: DATASET PROFILE ===")
    print("Shape:", df.shape)
    print("\nInfo:")
    df.info()
    print("\nDescribe (numeric):")
    print(df.describe())

    missing_pct = (df.isna().mean() * 100).round(2)
    missing_cols = missing_pct[missing_pct > 0].sort_values(ascending=False)
    print("\nMissing value percentages for columns with missing values:")
    print(missing_cols.to_string())

    # Task 2: Threshold-based missing-value handling (<5% drop rows, 5%-30% impute, >30% drop/encode)
    # Inspecting missing_cols:
    # - deck (~77.22% missing): >30% -> drop 'deck' (too sparse for reliable imputation)
    # - age (~19.87% missing): 5%-30% -> impute with median age
    # - embark_town (~0.22%) and embarked (~0.22%): <5% -> drop rows missing these
    cleaned = df.copy()
    if "deck" in cleaned.columns:
        cleaned = cleaned.drop(columns=["deck"])

    drop_cols = [c for c in ["embarked", "embark_town"]
                 if c in cleaned.columns]
    if drop_cols:
        cleaned = cleaned.dropna(subset=drop_cols)

    if "age" in cleaned.columns:
        cleaned["age"] = cleaned["age"].fillna(cleaned["age"].median())

    # Clean any remaining object/category nulls safely
    for col in cleaned.select_dtypes(include=["object", "category"]).columns:
        if cleaned[col].isna().any():
            cleaned[col] = cleaned[col].astype(str).fillna("missing")

    print("\n=== TASK 2: CLEANED SHAPE ===")
    print("Cleaned shape:", cleaned.shape)
    print("Remaining nulls:", int(cleaned.isna().sum().sum()))

    # Task 3: Univariate analysis on age and fare + IQR outliers + fare mean/median/mode
    print("\n=== TASK 3: UNIVARIATE ANALYSIS & IQR OUTLIERS ===")
    for col in ["age", "fare"]:
        s = cleaned[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = s[(s < lower) | (s > upper)]
        print(
            f"{col}: Q1={q1:.2f}, Q3={q3:.2f}, IQR={iqr:.2f}, bounds=[{lower:.2f}, {upper:.2f}], outliers={len(outliers)}")

    fare_mean = cleaned["fare"].mean()
    fare_median = cleaned["fare"].median()
    fare_mode = cleaned["fare"].mode().iloc[0]
    print(
        f"fare -> mean={fare_mean:.2f}, median={fare_median:.2f}, mode={fare_mode:.2f} (mean > median > mode => right-skewed)")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    sns.histplot(cleaned["age"], kde=True, ax=axes[0, 0])
    axes[0, 0].set_title("Age Distribution")
    sns.boxplot(x=cleaned["age"], ax=axes[0, 1])
    axes[0, 1].set_title("Age Box Plot")
    sns.histplot(cleaned["fare"], kde=True, ax=axes[1, 0])
    axes[1, 0].set_title("Fare Distribution")
    sns.boxplot(x=cleaned["fare"], ax=axes[1, 1])
    axes[1, 1].set_title("Fare Box Plot")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "task3_univariate_age_fare.png", dpi=150)
    plt.close()

    # Task 4: Bivariate survival breakdowns via boolean masking + exact 6-column correlation heatmap
    print("\n=== TASK 4: BIVARIATE SURVIVAL RATES (BOOLEAN MASKING) ===")
    for sex_val in cleaned["sex"].dropna().unique():
        rate = cleaned[cleaned["sex"] == sex_val]["survived"].mean()
        print(
            f"sex == '{sex_val}' -> survival rate: {rate:.4f} ({rate*100:.2f}%)")

    for pclass_val in sorted(cleaned["pclass"].dropna().unique()):
        rate = cleaned[cleaned["pclass"] == pclass_val]["survived"].mean()
        print(
            f"pclass == {pclass_val} -> survival rate: {rate:.4f} ({rate*100:.2f}%)")

    for sex_val in cleaned["sex"].dropna().unique():
        for pclass_val in sorted(cleaned["pclass"].dropna().unique()):
            mask = (cleaned["sex"] == sex_val) & (
                cleaned["pclass"] == pclass_val)
            rate = cleaned[mask]["survived"].mean()
            print(
                f"sex == '{sex_val}' & pclass == {pclass_val} -> survival rate: {rate:.4f} ({rate*100:.2f}%)")

    six_cols = ["survived", "pclass", "age", "sibsp", "parch", "fare"]
    corr_6x6 = cleaned[six_cols].copy()
    corr_6x6["survived"] = corr_6x6["survived"].astype(float)
    corr_matrix = corr_6x6.corr()

    print("\n6x6 Correlation Matrix (excluding adult_male and alone):")
    print(corr_matrix.round(4).to_string())

    # Top 2 strongest off-diagonal correlations by absolute value
    pairs = []
    for i in range(len(six_cols)):
        for j in range(i + 1, len(six_cols)):
            c1, c2 = six_cols[i], six_cols[j]
            val = corr_matrix.loc[c1, c2]
            pairs.append((abs(val), val, f"{c1} vs {c2}"))
    pairs.sort(reverse=True)
    print("\nTop 2 strongest correlations by |r|:")
    for _, val, pair_name in pairs[:2]:
        print(f"  {pair_name}: r = {val:.4f}")

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("6x6 Numeric Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "task4_corr_heatmap.png", dpi=150)
    plt.close()

    # Task 5: Multivariate "data story" (4 distinct charts)
    plt.figure(figsize=(8, 5))
    sns.barplot(data=cleaned, x="pclass",
                y="survived", hue="sex", errorbar=None)
    plt.title("Survival Rate by Passenger Class and Sex")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "task5_story_1_class_sex_survival.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=cleaned, x="survived", y="fare")
    plt.title("Fare Distribution by Survival Status")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "task5_story_2_fare_by_survived.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=cleaned, x="pclass", y="age", hue="survived")
    plt.title("Age by Class and Survival")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "task5_story_3_age_class_survived.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=cleaned, x="age", y="fare", hue="survived", alpha=0.7)
    plt.title("Age vs. Fare Colored by Survival")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "task5_story_4_age_fare_scatter.png", dpi=150)
    plt.close()

    # Task 6: Exploratory z-score standardization check on age and fare
    print("\n=== TASK 6: EXPLORATORY Z-SCORE CHECK ===")
    for col in ["age", "fare"]:
        mean_val = cleaned[col].mean()
        std_val = cleaned[col].std()
        z_col = (cleaned[col] - mean_val) / std_val
        print(f"{col} BEFORE -> mean={mean_val:.4f}, std={std_val:.4f}")
        print(f"{col} AFTER  -> mean={z_col.mean():.4f}, std={z_col.std():.4f}")


if __name__ == "__main__":
    main()
