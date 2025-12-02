import numpy as np
import torch
import json
from pathlib import Path
from sklearn.linear_model import LogisticRegression

# === Load saved embeddings ===

def load_embeddings():
    X = np.load("data/embeddings.npy")
    meta = []
    with open("data/meta.jsonl") as f:
        for line in f:
            meta.append(json.loads(line))
    return X, meta

# === Train linear classifier (again) ===

def train_classifier(X, y):
    clf = LogisticRegression(max_iter=5000)
    clf.fit(X, y)
    return clf

# === Influence-style gradient directions ===
# For logistic regression: gradient wrt weights = -(y - p)*x

def compute_grad(clf, x, y):
    # x is (d,) numpy
    x = x.reshape(1, -1)
    p = clf.predict_proba(x)[0]
    # target is y → compute gradient for that class
    # Loss = -log p[y]
    grad = -(1 - p[y]) * x if y == 1 else -(p[1]) * x
    # grad shape is (1, d)
    return grad.flatten()

def main():
    print("Loading embeddings...")
    X, meta = load_embeddings()
    
    labels = np.array([1 if m['label']=="eval" else 0 for m in meta])
    
    print("Training classifier...")
    clf = train_classifier(X, labels)

    # Choose one test point: a paraphrased eval example
    # Find such a sample in the metadata
    test_index = None
    for i, m in enumerate(meta):
        if m["label"]=="eval" and m["variant"]=="context":
            test_index = i
            break

    if test_index is None:
        raise ValueError("No eval-context test sample found.")

    x_test = X[test_index]
    y_test = labels[test_index]

    print(f"Test example: meta[{test_index}] = {meta[test_index]['text']}")

    # Gradient at test point
    g_test = compute_grad(clf, x_test, y_test)

    # Influence score for each training point
    scores = []
    for i in range(len(X)):
        g_i = compute_grad(clf, X[i], labels[i])
        score = np.dot(g_i, g_test)
        scores.append((score, i))

    # Sort by influence
    scores.sort(reverse=True, key=lambda x: x[0])

    # Save top 20 influential examples
    out_path = Path("data/influence_top.jsonl")
    with out_path.open("w") as f:
        for rank, (score, idx) in enumerate(scores[:20]):
            entry = {
                "rank": rank+1,
                "score": float(score),
                "text": meta[idx]["text"],
                "label": meta[idx]["label"],
                "variant": meta[idx]["variant"]
            }
            f.write(json.dumps(entry) + "\n")

    print("Saved top influential examples to data/influence_top.jsonl")

if __name__ == "__main__":
    main()
