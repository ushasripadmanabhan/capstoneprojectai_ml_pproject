from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "titanic.csv"
CHARTS_DIR = BASE_DIR / "charts"
MODEL_PATH = BASE_DIR / "best_titanic_pipeline.joblib"


def main() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    # Read the single committed offline CSV created in Task 1 (no second network/cache load)
    df = pd.read_csv(CSV_PATH)
    df = df.dropna(subset=["survived"]).copy()
    df["survived"] = df["survived"].astype(int)

    feature_cols = ["pclass", "sex", "age",
                    "sibsp", "parch", "fare", "embarked"]
    available_cols = [c for c in feature_cols if c in df.columns]
    X = df[available_cols].copy()
    y = df["survived"].copy()

    # Task 7: Stratified train/test split before any preprocessing
    print("=== TASK 7: STRATIFIED TRAIN/TEST SPLIT ===")
    print("Target class counts:\n", y.value_counts().to_string())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Task 8: Fit preprocessing strictly on training split inside ColumnTransformer + Pipeline
    num_features = [c for c in ["pclass", "age",
                                "sibsp", "parch", "fare"] if c in available_cols]
    cat_features = [c for c in ["sex", "embarked"] if c in available_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_features,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore")),
                ]),
                cat_features,
            ),
        ]
    )

    # Task 9 & 10: Train Logistic Regression, Decision Tree (plot_tree), and Random Forest
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    trained_pipes = {}
    metrics_rows = []

    plt.figure(figsize=(8, 6))
    for name, clf in models.items():
        pipe = Pipeline([
            ("prep", preprocessor),
            ("clf", clf),
        ])
        pipe.fit(X_train, y_train)
        trained_pipes[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        cm = confusion_matrix(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)

        metrics_rows.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1": round(f1, 4),
            "ROC_AUC": round(auc, 4),
        })

        print(f"\n--- {name} ---")
        print("Confusion Matrix:\n", cm)

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Classifiers")
    plt.legend()
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "task10_roc_curves.png", dpi=150)
    plt.close()

    # Decision Tree plot_tree with feature and class names
    dt_pipe = trained_pipes["Decision Tree"]
    feat_names = dt_pipe.named_steps["prep"].get_feature_names_out()
    plt.figure(figsize=(18, 9))
    plot_tree(
        dt_pipe.named_steps["clf"],
        feature_names=feat_names,
        class_names=["Not Survived", "Survived"],
        filled=True,
        rounded=True,
        fontsize=8,
    )
    plt.title("Decision Tree Classifier")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "task9_decision_tree.png", dpi=150)
    plt.close()

    print("\n=== TASK 10: CLASSIFIER COMPARISON TABLE ===")
    clf_table = pd.DataFrame(metrics_rows)
    print(clf_table.to_string(index=False))

    # Task 11: Imbalance handling comparison on training split only (Baseline vs class_weight='balanced' vs SMOTE)
    print("\n=== TASK 11: IMBALANCE HANDLING COMPARISON (TRAINING SPLIT ONLY) ===")
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    imb_results = []

    # (a) Baseline (no class weight / no oversampling)
    rf_base = RandomForestClassifier(
        n_estimators=200, random_state=42).fit(X_train_proc, y_train)
    pred_base = rf_base.predict(X_test_proc)
    imb_results.append({
        "Variant": "Baseline (No Imbalance Handling)",
        "Precision": round(precision_score(y_test, pred_base, zero_division=0), 4),
        "Recall": round(recall_score(y_test, pred_base, zero_division=0), 4),
        "F1": round(f1_score(y_test, pred_base, zero_division=0), 4),
    })

    # (b) class_weight='balanced'
    rf_bal = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42).fit(X_train_proc, y_train)
    pred_bal = rf_bal.predict(X_test_proc)
    imb_results.append({
        "Variant": "class_weight='balanced'",
        "Precision": round(precision_score(y_test, pred_bal, zero_division=0), 4),
        "Recall": round(recall_score(y_test, pred_bal, zero_division=0), 4),
        "F1": round(f1_score(y_test, pred_bal, zero_division=0), 4),
    })

    # (c) SMOTE oversampling applied ONLY to training split
    try:
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(random_state=42)
        X_train_sm, y_train_sm = smote.fit_resample(X_train_proc, y_train)
        rf_sm = RandomForestClassifier(
            n_estimators=200, random_state=42).fit(X_train_sm, y_train_sm)
        pred_sm = rf_sm.predict(X_test_proc)
        imb_results.append({
            "Variant": "SMOTE (Train Split Only)",
            "Precision": round(precision_score(y_test, pred_sm, zero_division=0), 4),
            "Recall": round(recall_score(y_test, pred_sm, zero_division=0), 4),
            "F1": round(f1_score(y_test, pred_sm, zero_division=0), 4),
        })
    except ImportError:
        print("imblearn not installed; install imbalanced-learn to run SMOTE.")

    print(pd.DataFrame(imb_results).to_string(index=False))

    # Task 12: GridSearchCV over Random Forest with oob_score=True
    print("\n=== TASK 12: GRIDSEARCHCV + OOB SCORE ===")
    param_grid = {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [4, 8, None],
        "clf__max_features": ["sqrt", "log2"],
    }
    gs_pipe = Pipeline([
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(oob_score=True, random_state=42)),
    ])
    grid = GridSearchCV(gs_pipe, param_grid=param_grid,
                        cv=5, scoring="f1", n_jobs=-1)
    grid.fit(X_train, y_train)

    best_rf_clf = grid.best_estimator_.named_steps["clf"]
    print("Best parameters:", grid.best_params_)
    print(f"Best CV F1: {grid.best_score_:.4f}")
    print(f"Best Estimator OOB Score: {best_rf_clf.oob_score_:.4f}")

    # Task 13: Regression side-task predicting 'fare' with multivariate LinearRegression
    print("\n=== TASK 13: FARE REGRESSION SIDE-TASK ===")
    reg_df = df.dropna(subset=["fare"]).copy()
    reg_features = [c for c in ["survived", "pclass", "age",
                                "sibsp", "parch", "sex", "embarked"] if c in reg_df.columns]
    X_reg = reg_df[reg_features]
    y_reg = reg_df["fare"]

    Xr_train, Xr_test, yr_train, yr_test = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42)
    reg_num = [c for c in ["survived", "pclass",
                           "age", "sibsp", "parch"] if c in reg_features]
    reg_cat = [c for c in ["sex", "embarked"] if c in reg_features]

    reg_prep = ColumnTransformer([
        ("num", Pipeline(
            [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), reg_num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
         ("ohe", OneHotEncoder(handle_unknown="ignore"))]), reg_cat),
    ])
    reg_model = Pipeline([
        ("prep", reg_prep),
        ("lr", LinearRegression()),
    ])
    reg_model.fit(Xr_train, yr_train)
    yr_pred = reg_model.predict(Xr_test)
    residuals = yr_test - yr_pred

    mae = mean_absolute_error(yr_test, yr_pred)
    rmse = np.sqrt(mean_squared_error(yr_test, yr_pred))
    r2 = r2_score(yr_test, yr_pred)
    n_obs = len(yr_test)
    p_feat = max(len(reg_features), 1)
    adj_r2 = 1 - (1 - r2) * (n_obs - 1) / max(n_obs - p_feat - 1, 1)

    print(
        f"MAE: {mae:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f} | Adjusted R2: {adj_r2:.4f}")

    plt.figure(figsize=(8, 5))
    plt.scatter(yr_pred, residuals, alpha=0.65)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Predicted Fare")
    plt.ylabel("Residuals (Actual - Predicted)")
    plt.title("Fare Regression Residuals vs. Predicted")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "task13_fare_residuals.png", dpi=150)
    plt.close()

    # Task 14: Combined final summary table (separate metric groups for classifiers vs regression)
    print("\n=== TASK 14: FINAL SUMMARY TABLE ===")
    print("Classifier Metrics:")
    print(clf_table[["Model", "Accuracy", "Precision",
          "Recall", "F1", "ROC_AUC"]].to_string(index=False))

    reg_summary = pd.DataFrame([{
        "Model": "Linear Regression (Fare)",
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "Adjusted_R2": round(adj_r2, 4),
    }])
    print("\nRegression Metrics:")
    print(reg_summary.to_string(index=False))

    # Task 15: Save best complete pipeline (preprocessing + estimator) and reload to verify on raw input
    best_full_pipeline = grid.best_estimator_
    joblib.dump(best_full_pipeline, MODEL_PATH)

    reloaded_pipeline = joblib.load(MODEL_PATH)
    sample_raw = X_test.iloc[:3]
    sample_preds = reloaded_pipeline.predict(sample_raw)
    print("\n=== TASK 15: JOBLIB RELOAD VERIFICATION ON RAW INPUT ===")
    print("Sample raw rows:\n", sample_raw.to_string(index=False))
    print("Reloaded pipeline predictions:", sample_preds.tolist())


if __name__ == "__main__":
    main()
