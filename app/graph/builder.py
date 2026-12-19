from collections import deque

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data


# Maximum number of earlier neighbors per relationship.
RELATION_LIMITS = {
    "account_id": 3,
    "device_id": 3,
    "merchant_id": 2,
}


def build_transaction_graph(df: pd.DataFrame) -> nx.DiGraph:
    """Build a directed graph from financial transactions."""

    if df.empty:
        raise ValueError("Transaction dataset is empty")

    if df["split"].nunique() != 1:
        raise ValueError("Build each dataset split separately")

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    df = df.sort_values(
        ["timestamp", "transaction_id"]
    ).reset_index(drop=True)

    graph = nx.DiGraph()

    histories = {
        column: {} for column in RELATION_LIMITS
    }

    for node_id, row in enumerate(df.itertuples(index=False)):

        hour = (
            row.timestamp.hour
            + row.timestamp.minute / 60
        )

        angle = 2 * np.pi * hour / 24

        features = [
            np.log1p(row.amount),
            np.sin(angle),
            np.cos(angle),
        ]

        graph.add_node(
            node_id,
            transaction_id=row.transaction_id,
            features=features,
            label=int(row.is_fraud),
        )

        # Connect this transaction to earlier transactions
        # that share an account, device, or merchant.
        for column, limit in RELATION_LIMITS.items():

            entity_id = getattr(row, column)

            history = histories[column].setdefault(
                entity_id,
                deque(maxlen=limit),
            )

            for previous_node in history:

                if graph.has_edge(previous_node, node_id):

                    graph[previous_node][node_id][
                        "relations"
                    ].append(column)

                else:
                    graph.add_edge(
                        previous_node,
                        node_id,
                        relations=[column],
                    )

            history.append(node_id)

    return graph


def to_pyg_data(graph: nx.DiGraph) -> Data:
    """Convert a NetworkX graph into PyTorch Geometric data."""

    nodes = list(range(graph.number_of_nodes()))

    # The node feature matrix.
    x = torch.tensor(
        [graph.nodes[node]["features"] for node in nodes],
        dtype=torch.float32,
    )

    # Ground-truth classification labels.
    y = torch.tensor(
        [graph.nodes[node]["label"] for node in nodes],
        dtype=torch.long,
    )

    # Graph connectivity.
    edge_index = torch.tensor(
        list(graph.edges()),
        dtype=torch.long,
    ).reshape(-1, 2).t().contiguous()

    return Data(
        x=x,
        edge_index=edge_index,
        y=y,
    )