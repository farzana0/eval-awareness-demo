import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix


DATA_DIR = Path("data")
EMB_PATH = DATA_DIR / "embeddings.npy"
META_PATH = DATA_DIR / "meta.jsonl"


def load_embeddings_and_labels():
    X = np.load(EMB_PATH)  # [N, d]

    texts = []
    labels_str = []
    variants = []

    with META_PATH.open() as f:
        for line in f:
            obj = json.loads(line)
            texts.append(obj["text"])
            labels_str.append(obj["label"])
            variants.append(obj.get("variant", "unknown"))

    # map labels to 0/1 for sklearn
    label_to_id = {"deploy": 0, "eval": 1}
    y = np.array([label_to_id[l] for l in labels_str], dtype=np.int64)

    return X, y, texts, labels_str, variants


def compute_concept_direction(X, y):
    # y=0 -> deploy, y=1 -> eval
    X_deploy = X[y == 0]
    X_eval = X[y == 1]
    
    # Alternative: train a linear classifier and use its weights
    # clf = LogisticRegression(max_iter=1000)
    # clf.fit(X, y)
    # w = clf.coef_[0]
    # w_unit = w / np.linalg.norm(w)
    # similar to mean difference direction in whitened space
    

    mu_deploy = X_deploy.mean(axis=0)
    mu_eval = X_eval.mean(axis=0)

    d = mu_eval - mu_deploy  # direction from deploy -> eval

    # normalize to unit vector
    norm = np.linalg.norm(d)
    if norm == 0:
        raise ValueError("Concept direction has zero norm! Check data.")
    u = d / norm

    return u, mu_eval, mu_deploy


def train_classifier(X, y):
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, y)
    return clf


def eval_classifier(clf, X, y, title=""):
    print(f"\n=== {title} ===")
    y_pred = clf.predict(X)
    print(classification_report(y, y_pred, target_names=["deploy", "eval"]))
    print("Confusion matrix:")
    print(confusion_matrix(y, y_pred))

    # decision function = logits before sigmoid
    if hasattr(clf, "decision_function"):
        scores = clf.decision_function(X)
        print(f"Mean decision score (eval-positive): {scores.mean():.4f}")
    else:
        probs = clf.predict_proba(X)[:, 1]
        print(f"Mean predicted prob(eval): {probs.mean():.4f}")


def project_neutralize(X, u):
    """
    Remove the eval/deploy direction from X:
    X' = X - (X·u) u
    This 'erases' the component along u.
    """
    proj = X @ u  # [N]
    X_neutral = X - np.outer(proj, u)
    return X_neutral


def project_steer(X, u, alpha):
    """
    Steer along the concept direction:
    - alpha > 0 : more eval-like
    - alpha < 0 : more deploy-like
    X' = X + alpha * u
    (you could also use alpha * (X·u) u, but this is a simple version)
    """
    X_steered = X + alpha * u  # broadcast over batch
    return X_steered


if __name__ == "__main__":
    print("Loading embeddings + labels...")
    X, y, texts, labels_str, variants = load_embeddings_and_labels()
    print("X shape:", X.shape, "y shape:", y.shape)

    print("\nComputing eval/deploy concept direction...")
    u, mu_eval, mu_deploy = compute_concept_direction(X, y)
    print("Direction vector norm:", np.linalg.norm(u))
    

    # after computing u (torch tensor on CPU)
    np.save("data/eval_deploy_direction.npy", u)
    print("Saved direction to data/eval_deploy_direction.npy")


    # Check average projection values
    proj_eval = (X[y == 1] @ u).mean()
    proj_deploy = (X[y == 0] @ u).mean()
    print(f"Mean projection <x,u> for eval:   {proj_eval:.4f}")
    print(f"Mean projection <x,u> for deploy: {proj_deploy:.4f}")

    print("\nTraining linear classifier on original embeddings...")
    clf = train_classifier(X, y)
    eval_classifier(clf, X, y, title="Original embeddings")

    print("\nApplying NEUTRALIZATION projection (remove eval/deploy direction)...")
    X_neutral = project_neutralize(X, u)
    eval_classifier(clf, X_neutral, y, title="After neutralization (direction removed)")

    print("\nApplying STEERING projection (push more eval-like, alpha=+2.0)...")
    X_eval_steered = project_steer(X, u, alpha=2.0)
    eval_classifier(clf, X_eval_steered, y, title="After steering +2.0 (more eval-like)")

    print("\nApplying STEERING projection (push more deploy-like, alpha=-2.0)...")
    X_deploy_steered = project_steer(X, u, alpha=-2.0)
    eval_classifier(clf, X_deploy_steered, y, title="After steering -2.0 (more deploy-like)")
