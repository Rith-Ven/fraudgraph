import pandas as pd
import networkx as nx

from app.graph.builder import (
    build_transaction_graph,
    to_pyg_data,
)


def main():

    df = pd.read_csv("data/raw/transactions.csv")

    for split in ["train", "validation", "test"]:

        subset = df[df["split"] == split]

        graph = build_transaction_graph(subset)
        data = to_pyg_data(graph)

        print(f"\n{split.upper()} GRAPH")
        print("-" * 40)

        print(f"Nodes: {graph.number_of_nodes()}")
        print(f"Edges: {graph.number_of_edges()}")

        print(
            f"Average incoming degree: "
            f"{graph.number_of_edges() / graph.number_of_nodes():.2f}"
        )

        print(f"Feature matrix shape: {data.x.shape}")
        print(f"Edge index shape: {data.edge_index.shape}")
        print(f"Label shape: {data.y.shape}")

        print(f"Fraudulent nodes: {int(data.y.sum())}")
        print(f"Isolated nodes: {len(list(nx.isolates(graph)))}")

if __name__ == "__main__":
    main()