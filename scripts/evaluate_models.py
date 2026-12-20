import json
from pathlib import Path

import joblib
import pandas as pd

from app.graph.builder import (
    build_transaction_graph,
    to_pyg_data,
)

from app.models.baseline import extract_graph_features
from app.models.evaluation import evaluate_model
from app.services.inference import FraudInferenceService


def main():

    df = pd.read_csv("data/raw/transactions.csv")

    test_df = df[df["split"] == "test"]

    graph = build_transaction_graph(test_df)
    data = to_pyg_data(graph)

    labels = data.y.numpy()

    results = {}

    baseline_names = [
        "logistic_regression",
        "random_forest",
        "graph_random_forest",
    ]

    for name in baseline_names:

        artifact = joblib.load(
            f"artifacts/{name}.joblib"
        )

        model = artifact["model"]
        threshold = artifact["threshold"]

        if name == "graph_random_forest":
            features = extract_graph_features(graph)
        else:
            features = data.x.numpy()

        scores = model.predict_proba(features)[:, 1]

        results[name] = evaluate_model(
            labels,
            scores,
            threshold,
        )

    # Evaluate the trained GNN.
    service = FraudInferenceService()

    scores = service.score_graph(graph)

    results["gnn"] = evaluate_model(
        labels,
        scores,
        service.threshold,
    )

    print("\nFraudGraph Final Test Results")
    print("-" * 70)

    print(f"Test transactions: {len(labels)}")
    print(f"Fraudulent transactions: {labels.sum()}")
    print(f"Graph edges: {graph.number_of_edges()}")

    summary = pd.DataFrame(results).T

    print(
        summary[
            [
                "accuracy",
                "precision",
                "recall",
                "f1",
                "average_precision",
                "roc_auc",
            ]
        ].round(4)
    )

    best_baseline = max(
        results[name]["average_precision"]
        for name in baseline_names
    )

    gnn_ap = results["gnn"]["average_precision"]

    improvement = (
        (gnn_ap - best_baseline)
        / best_baseline
        * 100
    )

    print(
        f"\nGNN AP improvement over best baseline: "
        f"{improvement:+.2f}%"
    )

    output_path = Path("artifacts/test_results.json")

    with open(output_path, "w") as file:
        json.dump(results, file, indent=4)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()