import argparse
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


def preprocess(df, target):

    df = df.copy()

    # remove customerID but keep it for predictions later
    ids = df["customerID"]

    # convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    df = df.dropna()

    y = df[target].map({"Yes":1, "No":0})

    X = df.drop(columns=[target, "customerID"])

    # identify categorical columns
    cat_cols = X.select_dtypes(include=["object"]).columns

    # one hot encoding
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

    return X, y, ids.loc[X.index]


def evaluate_model(model, X_test, y_test):

    preds = model.predict(X_test)

    scores = model.decision_function(X_test)

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    auc = roc_auc_score(y_test, scores)

    cm = confusion_matrix(y_test, preds)

    return acc, prec, rec, f1, auc, cm, preds, scores


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--data", required=True)
    parser.add_argument("--target", default="Churn")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--C", nargs="+", type=float, required=True)

    args = parser.parse_args()

    df = pd.read_csv(args.data)

    X, y, ids = preprocess(df, args.target)

    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, ids,
        test_size=args.test_size,
        stratify=y,
        random_state=42
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    results = []

    best_model = None
    best_auc = 0
    best_preds = None
    best_scores = None

    for c in args.C:

        model = SVC(kernel="linear", C=c)

        model.fit(X_train, y_train)

        acc, prec, rec, f1, auc, cm, preds, scores = evaluate_model(model, X_test, y_test)

        n_sv = model.n_support_.sum()

        print("\n========================")
        print(f"C = {c}")
        print("========================")

        print("Confusion Matrix:")
        print(cm)

        print(f"Accuracy : {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall   : {rec:.4f}")
        print(f"F1 Score : {f1:.4f}")
        print(f"ROC-AUC  : {auc:.4f}")
        print(f"Support Vectors: {n_sv}")

        results.append({
            "C": c,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "roc_auc": auc,
            "support_vectors": n_sv
        })

        if auc > best_auc:
            best_auc = auc
            best_model = model
            best_preds = preds
            best_scores = scores

    results_df = pd.DataFrame(results)

    results_df.to_csv("svm_linear_results.csv", index=False)

    pred_df = pd.DataFrame({
        "CustomerID": id_test.values,
        "Actual": y_test.values,
        "Predicted": best_preds,
        "Score": best_scores
    })

    pred_df.to_csv("test_predictions.csv", index=False)

    print("\nSaved:")
    print("svm_linear_results.csv")
    print("test_predictions.csv")


if __name__ == "__main__":
    main()