import json
from pathlib import Path

import joblib
import pandas as pd

from app.graph.builder import(
    build_transaction_graph,
    to_pyg_data,
)

from app.models.baseline import (
    create_baseline_models,
    extract_graph_features,
)

from app.models.evaluation import (
    evaluate_model,
    find_best_threshold,
)


def main():

    df = pd.read_csv("data/raw/transactions.csv")

    train_graph = build_transaction_graph(
        df[df["split"] == "train"]
    )

    validation_graph = build_transaction_graph(
        df[df["split"] == "validation"]
    )

    train = to_pyg_data(train_graph)
    validation = to_pyg_data(validation_graph)

    y_train = train.y.numpy()
    y_validation = validation.y.numpy()

    models = create_baseline_models()

    artifact_dir = Path("artifacts")
    artifact_dir.mkdir(parents = True, exist_ok = True)

    results = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")

        if name == "graph_random_forest":
            X_train = extract_graph_features(train_graph)
            X_validation = extract_graph_features(validation_graph)

        else:
            X_train = train.x.numpy()
            X_validation = validation.x.numpy()

        #Train the model
        model.fit(X_train, y_train)

        #Calculate fraud probabilities
        probabilities = model.predict_proba(X_validation)[:,1]

        #Choose the threshold using validation data
        threshold = find_best_threshold(
            y_validation,
            probabilities,
        )

        metrics = evaluate_model(
            y_validation,
            probabilities,
            threshold,
        )

        results[name] = metrics

        print("-" * 40)

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

        # Save the trained model and its threshold.
        joblib.dump(
            {
                "model": model,
                "threshold": threshold,
            },
            artifact_dir / f"{name}.joblib",
        )

    with open(
        artifact_dir / "baseline_results.json", "w"
    ) as file:
        json.dump(results, file, indent=4)

    print("\nBaseline Model Comparison")
    print("-" * 60)

    summary = pd.DataFrame(results).T

    print(
        summary[
            ["precision", "recall", "f1", "average_precision"]
        ].round(4)
    )


if __name__ == "__main__":
    main()


