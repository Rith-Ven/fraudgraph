from pathlib import Path

import networkx as nx
import numpy as np
import torch

from app.models.gnn import (
    FraudGCN,
    prepare_gnn_data,
    predict_probabilities,
)


class FraudInferenceService:
    """Load a trained GNN and perform fraud risk inference."""

    def __init__(
        self,
        model_path: str = "artifacts/gnn_model.pt",
    ):

        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Model checkpoint not found: {model_path}"
            )

        checkpoint = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True,
        )

        self.model = FraudGCN(
            in_channels=checkpoint["in_channels"],
            hidden_channels=checkpoint["hidden_channels"],
            dropout=checkpoint["dropout"],
        )

        self.model.load_state_dict(
            checkpoint["state_dict"]
        )

        self.model.eval()

        self.mean = checkpoint["mean"]
        self.std = checkpoint["std"]
        self.threshold = checkpoint["threshold"]

    def score_graph(self, graph: nx.DiGraph) -> np.ndarray:
        """Generate fraud risk scores for every graph node."""

        data = prepare_gnn_data(graph)

        # Use normalization statistics saved during training.
        data.x = (data.x - self.mean) / self.std

        return predict_probabilities(
            self.model,
            data,
        )

    def classify_graph(self, graph: nx.DiGraph) -> np.ndarray:
        """Convert risk scores into binary classifications."""

        scores = self.score_graph(graph)

        return (scores >= self.threshold).astype(int)