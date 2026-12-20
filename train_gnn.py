import copy
import json

from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import average_precision_score

from app.graph.builder import build_transaction_graph

from app.models.gnn import (
    FraudGCN,
    prepare_gnn_data,
    predict_probabilities,
)

from app.models.evaluation import (
    evaluate_model,
    find_best_threshold,
)

def main():

    torch.manual_seed(42)
    torch.set_nnum_threads(2)

    df = pd.read_csv("data/raw/transactions.csv")

    train_graph = build_transaction_graph(
        df[df["split"] == "train"]
    )

    validation_graph = build_transaction_graph(
        df[df["split"] == "validation"]
    )

    train = prepare_gnn_data(train_graph)
    validation = prepare_gnn_data(validation_graph)

    # Calculate normalization statistics from training only

    mean = train.x.mean(dim = 0)

    std = train.x.std(
        dim = 0,
        unbiased = False,
    ).clamp(min=1e-6)

    train.x = (train.x - mean) / std
    validation.x = (validation.x - mean) / std

    model = FraudGCN(
        in_channels = 9,
        hidden_channels = 32,
        dropout = 0.3,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr = 0.005,
        weight_decay = 1e-4
    )

    # Compensate for class imbalance
    positive_count = train.y.sum().float()
    negative_count = len(train.y) - positive_count

    positive_weight = negative_count / positive_count

    criterion = nn.BCEWithLogitsLoss(
        pos_weight = positive_weight,
    )

    best_ap = -1.0
    best_state = None
    best_epoch = 0

    patience = 30
    epochs_without_improvement = 0

    training_history = []

    print("\nTraining FraudGraph GCN")
    print("-" * 60)

    print(f"Training nodes: {train.num_nodes}")
    print(f"Training edges: {train.num_edges}")

    print(
        f"Positive class weight: "
        f"{positive_weight.item():.2f}"
    )

    print(
        f"Trainable parameters: "
        f"{sum(p.numel() for p in model.parameters())}"
    )

    for epoch in range(1,201):

        model.train()

        #Reset gradients from the previous epoch
        optimizer.zero_grad()

        #Forward pass
        logits = model(
            train.x,
            train.edge_index,
        )

        #Calculate prediction error
        loss = criterion(
            logits,
            train.y.float()
        )

        #Backpropagation
        loss.backward()

        #Update model parameters
        optimizer.step()

        # Evaluate using the independent validation graph
        probabilities = predict_probabilities(
            model, 
            validation,
        )

        validation_ap = average_precision_score(
            validation.y.numper(),
            probabilities
        )

        training_history.append[{
            "epoch": epoch,
            "loss": loss.item(),
            "validation_ap": float(validation_ap),
        }]

        # Keep the best-performing model.
        if validation_ap > best_ap:

            best_ap = validation_ap

            best_state = copy.deepcopy(
                model.state_dict()
            )

            best_epoch = epoch
            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        if epoch == 1 or epoch % 10 == 0:

            print(
                f"Epoch {epoch:03d} | "
                f"Loss: {loss.item():.4f} | "
                f"Validation AP: {validation_ap:.4f}"
            )

        # Stop when validation performance stops improving.
        if epochs_without_improvement >= patience:

            print(f"Early stopping at epoch {epoch}")
            break

    # Restore the best checkpoint.
    model.load_state_dict(best_state)

    probabilities = predict_probabilities(
        model,
        validation,
    )

    threshold = find_best_threshold(
        validation.y.numpy(),
        probabilities,
    )

    metrics = evaluate_model(
        validation.y.numpy(),
        probabilities,
        threshold,
    )

    print("\nGNN Validation Results")
    print("-" * 40)

    print(f"Best epoch: {best_epoch}")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    artifact_dir = Path("artifacts")
    artifact_dir.mkdir(exist_ok=True)

    # Save everything needed for future inference.
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_channels": 9,
            "hidden_channels": 32,
            "dropout": 0.3,
            "mean": mean,
            "std": std,
            "threshold": threshold,
        },
        artifact_dir / "gnn_model.pt",
    )

    with open(
        artifact_dir / "gnn_results.json", "w"
    ) as file:
        json.dump(metrics, file, indent=4)

    with open(
        artifact_dir / "training_history.json", "w"
    ) as file:
        json.dump(training_history, file, indent=4)

    print("\nModel saved to artifacts/gnn_model.pt")


if __name__ == "__main__":
    main()

