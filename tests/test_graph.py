import pytest
import pandas as pd
import torch

from app.data.generator import generate_transactions
from app.graph.builder import (
    build_transaction_graph,
    to_pyg_data,
)


@pytest.fixture
def transactions():
    return generate_transactions(n_transactions=200)


def test_node_count(transactions):
    graph = build_transaction_graph(transactions)

    assert graph.number_of_nodes() == 200


def test_edges_exist(transactions):
    graph = build_transaction_graph(transactions)

    assert graph.number_of_edges() > 0


def test_edges_are_chronological(transactions):
    graph = build_transaction_graph(transactions)

    assert all(
        source < destination
        for source, destination in graph.edges()
    )


def test_bounded_incoming_degree(transactions):
    graph = build_transaction_graph(transactions)

    assert all(
        degree <= 8
        for _, degree in graph.in_degree()
    )


def test_pyg_feature_shape(transactions):
    graph = build_transaction_graph(transactions)
    data = to_pyg_data(graph)

    assert data.x.shape == (200, 3)


def test_pyg_edge_shape(transactions):
    graph = build_transaction_graph(transactions)
    data = to_pyg_data(graph)

    assert data.edge_index.shape == (
        2, graph.number_of_edges()
    )


def test_pyg_label_shape(transactions):
    graph = build_transaction_graph(transactions)
    data = to_pyg_data(graph)

    assert data.y.shape == (200,)


def test_mixed_splits_rejected():
    train = generate_transactions(
        n_transactions=100,
        split="train",
    )

    test = generate_transactions(
        n_transactions=100,
        split="test",
    )

    with pytest.raises(ValueError):
        build_transaction_graph(
            pd.concat([train, test])
        )


def test_labels_not_used_as_features(transactions):
    original = to_pyg_data(
        build_transaction_graph(transactions)
    )

    modified = transactions.copy()
    modified["is_fraud"] = 1 - modified["is_fraud"]

    changed = to_pyg_data(
        build_transaction_graph(modified)
    )

    assert torch.equal(original.x, changed.x)

    assert torch.equal(
        original.edge_index,
        changed.edge_index,
    )

    assert not torch.equal(original.y, changed.y)