"""
Comparative study of ML classifiers for network intrusion detection (KDD Cup 1999).

What this script does, in order:
  1. Loads the KDD Cup 1999 10% file and removes duplicate records.
  2. Maps the 23 raw labels to the 5 standard classes (Normal, DoS, Probe, R2L, U2R).
  3. Splits into train/test (stratified) BEFORE any fitting, so nothing leaks.
  4. Builds one Pipeline per model: one-hot encode categoricals + scale numerics + classifier.
  5. Reports accuracy, macro precision/recall/F1, and train/predict time for six classifiers.
  6. Saves a results table, comparison chart, and confusion matrix for the best model.

Run:  python ids_rewrite.py --data kddcup.data_10_percent_corrected --out results
"""
import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
SVM_MAX_TRAIN = 30_000  # RBF-SVM scales badly with rows, so it trains on a stratified subset

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label",
]
CATEGORICAL = ["protocol_type", "service", "flag"]

ATTACK_CATEGORY = {
    "normal": "Normal",
    **{a: "DoS" for a in ["back", "land", "neptune", "pod", "smurf", "teardrop"]},
    **{a: "Probe" for a in ["ipsweep", "nmap", "portsweep", "satan"]},
    **{a: "R2L" for a in ["ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy",
                          "warezclient", "warezmaster"]},
    **{a: "U2R" for a in ["buffer_overflow", "loadmodule", "perl", "rootkit"]},
}


def load_data(path):
    df = pd.read_csv(path, header=None, names=COLUMNS)
    print(f"Loaded {len(df):,} rows")
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {before - len(df):,} duplicate rows ({(before - len(df)) / before:.1%}); "
          f"{len(df):,} unique rows remain")
    df["label"] = df["label"].str.rstrip(".").map(ATTACK_CATEGORY)
    return df


def make_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM (RBF)": SVC(),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    }


def make_pipeline(clf, numeric):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("num", StandardScaler(), numeric),
    ])
    return Pipeline([("prep", pre), ("clf", clf)])


def main(data_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df = load_data(data_path)
    print("\nClass counts (after de-duplication):")
    print(df["label"].value_counts().to_string())

    X, y = df.drop(columns="label"), df["label"]
    numeric = [c for c in X.columns if c not in CATEGORICAL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE)
    print(f"\nTrain: {len(X_train):,} rows | Test: {len(X_test):,} rows")

    rows, fitted = [], {}
    for name, clf in make_models().items():
        Xt, yt = X_train, y_train
        if name == "SVM (RBF)" and len(X_train) > SVM_MAX_TRAIN:
            Xt, _, yt, _ = train_test_split(X_train, y_train, train_size=SVM_MAX_TRAIN,
                                            stratify=y_train, random_state=RANDOM_STATE)
        pipe = make_pipeline(clf, numeric)
        t0 = time.perf_counter(); pipe.fit(Xt, yt); fit_s = time.perf_counter() - t0
        t0 = time.perf_counter(); pred = pipe.predict(X_test); pred_s = time.perf_counter() - t0
        p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
        rows.append({"Model": name, "Accuracy": accuracy_score(y_test, pred),
                     "Macro Precision": p, "Macro Recall": r, "Macro F1": f1,
                     "Train time (s)": fit_s, "Predict time (s)": pred_s})
        fitted[name] = pred
        print(f"{name:20s} acc={rows[-1]['Accuracy']:.4f} macroF1={f1:.4f} "
              f"train={fit_s:.1f}s predict={pred_s:.1f}s")

    results = pd.DataFrame(rows).sort_values("Macro F1", ascending=False).round(4)
    results.to_csv(os.path.join(out_dir, "results.csv"), index=False)
    print("\n", results.to_string(index=False))

    best = results.iloc[0]["Model"]
    print(f"\nPer-class report for best model by macro F1: {best}")
    report = classification_report(y_test, fitted[best], zero_division=0)
    print(report)
    with open(os.path.join(out_dir, "best_model_report.txt"), "w") as fh:
        fh.write(f"{best}\n\n{report}")

    # Chart 1: accuracy vs macro F1 (the gap shows why accuracy alone is misleading)
    ax = results.set_index("Model")[["Accuracy", "Macro F1"]].plot.bar(figsize=(10, 5), rot=20)
    ax.set_ylim(0, 1.05); ax.set_title("Accuracy vs Macro-F1 by classifier (KDD'99, de-duplicated)")
    ax.set_ylabel("Score"); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "model_comparison.png"), dpi=150); plt.close()

    # Chart 2: training time (log scale, models differ by orders of magnitude)
    ax = results.set_index("Model")["Train time (s)"].plot.bar(figsize=(10, 5), rot=20, logy=True)
    ax.set_title("Training time by classifier (log scale)"); ax.set_ylabel("Seconds")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "training_time.png"), dpi=150); plt.close()

    # Chart 3: confusion matrix of the best model
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(y_test, fitted[best], ax=ax, cmap="Blues",
                                            colorbar=False, values_format="d")
    ax.set_title(f"Confusion matrix: {best}"); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix_best.png"), dpi=150); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="kddcup.data_10_percent_corrected")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    main(a.data, a.out)
