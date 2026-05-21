import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os
from generate_dataset import generate_dataset

def train():
    # ── Generate dataset if not exists ───────────────────────────────────────
    if not os.path.exists("dataset.csv"):
        generate_dataset()

    # ── Load dataset ──────────────────────────────────────────────────────────
    print("\nLoading dataset...")
    df = pd.read_csv("dataset.csv")
    print(f"Total samples: {len(df)}")
    print(f"Legitimate: {len(df[df['label'] == 0])}")
    print(f"Phishing:   {len(df[df['label'] == 1])}")

    # ── Split features and labels ─────────────────────────────────────────────
    X = df.drop('label', axis=1)
    y = df['label']

    # ── Train/test split ──────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Testing samples:  {len(X_test)}")

    # ── Train Random Forest ───────────────────────────────────────────────────
    print("\nTraining Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=100,    # 100 decision trees
        max_depth=10,        # max tree depth
        random_state=42
    )
    model.fit(X_train, y_train)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\n{'='*45}")
    print(f"  MODEL EVALUATION")
    print(f"{'='*45}")
    print(f"  Accuracy: {accuracy * 100:.2f}%")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred,
          target_names=['Legitimate', 'Phishing']))

    print(f"  Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"  True Legitimate: {cm[0][0]}  |  False Phishing: {cm[0][1]}")
    print(f"  False Legit:     {cm[1][0]}  |  True Phishing:  {cm[1][1]}")

    # ── Feature importance ────────────────────────────────────────────────────
    feature_names = X.columns.tolist()
    importances   = model.feature_importances_
    sorted_idx    = importances.argsort()[::-1]

    print(f"\n  Top 5 Most Important Features:")
    for i in range(min(5, len(feature_names))):
        idx = sorted_idx[i]
        print(f"  {i+1}. {feature_names[idx]:<25} {importances[idx]:.4f}")

    # ── Save model ────────────────────────────────────────────────────────────
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    print(f"\n  Model saved → model.pkl")
    print(f"{'='*45}\n")

if __name__ == "__main__":
    train()
