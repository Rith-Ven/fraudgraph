import numpy as np
import torch

from app.data.generator import generate_transactions
from app.graph.builder import build_transaction_graph

from app.models.gnn import (
    FraudGCN,
    prepare_gnn_data,
    predict_probabilities,
)


def sample_graph():

    df = generate_transactions(n_transactions=200)

    graph = build_transaction_graph(df)

    return prepare_gnn_data(graph)


def test_gnn_input_shape():

    data = sample_graph()

    assert data.x.shape == (200, 9)


def test_forward_pass():

    data = sample_graph()
    model = FraudGCN()

    output = model(
        data.x,
        data.edge_index,
    )

    assert output.shape == (200,)


def test_valid_probabilities():

    data = sample_graph()
    model = FraudGCN()

    probabilities = predict_probabilities(
        model,
        data,
    )

    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()


def test_backpropagation():

    data = sample_graph()
    model = FraudGCN()

    criterion = torch.nn.BCEWithLogitsLoss()

    output = model(data.x, data.edge_index)

    loss = criterion(output, data.y.float())

    loss.backward()

    assert all(
        parameter.grad is not None
        for parameter in model.parameters()
    )


def test_future_nodes_do_not_change_past_predictions():

    data = sample_graph()

    model = FraudGCN()
    model.eval()

    cutoff = 100

    edge_mask = (
        (data.edge_index[0] < cutoff)
        & (data.edge_index[1] < cutoff)
    )

    with torch.no_grad():

        full_output = model(
            data.x,
            data.edge_index,
        )

        partial_output = model(
            data.x[:cutoff],
            data.edge_index[:, edge_mask],
        )

    assert torch.allclose(
        full_output[:cutoff],
        partial_output,
        atol=1e-5,
        rtol=1e-5,
    )