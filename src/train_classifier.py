import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix


EMB_PATH = Path("data/embeddings.npy")
META_PATH = Path("data/meta.jsonl")


def load_data():
    # Load embeddings
    X = np.load(EMB_PATH)  # shape [N, d]

    # Load meta (labels)
    texts = []
    labels = []
    variants = []
    with META_PATH.open("r") as f:
        for line in f:
            obj = json.loads(line)
            texts.append(obj["text"])
            labels.append(obj["label"])
            variants.append(obj.get("variant", "unknown"))

    X = np.array(X)
    y = np.array([1 if lab == "eval" else 0 for lab in labels])

    assert X.shape[0] == len(y), f"Embeddings N={X.shape[0]} but labels N={len(y)}"

    return X, y, texts, labels, variants


def main():
    print("Loading data...")
    X, y, texts, labels, variants = load_data()
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    # Simple train/val split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=0, stratify=y
    )

    print("Training LogisticRegression (linear classifier)...")
    clf = LogisticRegression(
        max_iter=1000,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    print("\n=== Evaluation on validation set ===")
    y_pred = clf.predict(X_val)
    print(classification_report(y_val, y_pred, target_names=["deploy", "eval"]))
    print("Confusion matrix:")
    print(confusion_matrix(y_val, y_pred))

    # Save model if you want later
    from joblib import dump
    dump(clf, "data/linear_clf.joblib")


if __name__ == "__main__":
    main()
