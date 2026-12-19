import networkx as nx
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def create_baseline_models() -> dict:
    """Initialize traditional machine learning models."""

    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter = 1000,
                random_state = 42,
            ),
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=150,
            max_depth = 12,
            min_samples_leaf = 5,
            class_weight = "balanced",
            random_state = 42,
            n_jobs = -1,
        ),

        "graph_random_forest": RandomForestClassifier(
            n_estimators = 150,
            max_depth = 12,
            min_samples_leaf = 5,
            class_weight = "balanced",
            random_state = 42,
            n_jobs = -1,
        ),
    }

def extract_graph_features(graph: nx.DiGraph) -> np.ndarray:
    """Calculate features using only incoming graph neighbors."""

    features = []

    for node in range(graph.number_of_nodes()):
        neighbors = list(graph.predecessors(node))

        account_count = 0
        device_count = 0
        merchant_count = 0

        for neighbor in neighbors:
            relations = graph[neighbor][node]["relations"]

            account_count += int("account_id" in relations)
            device_count += int("device_id" in relations)
            merchant_count += int("merchant_id" in relations)

        neighbor_amounts = [
            graph.nodes[n]["features"][0]
            for n in neighbors
        ]

        mean_amount = (
            np.mean(neighbor_amounts)
            if neighbor_amounts else 0.0
        )

        max_amount = (
            np.max(neighbor_amounts)
            if neighbor_amounts else 0.0
        )

        features.append([
            *graph.nodes[node]["features"],
            len(neighbors),
            account_count,
            device_count,
            merchant_count,
            mean_amount,
            max_amount,
        ])

    return np.array(features, dtype = np.float32)