import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GCNConv

from app.graph.builder import to_pyg_data
from app.models.baseline import extract_graph_features

class FraudGCN(nn.Module):
    """Graph convolutional network for fraud classification."""
    def __init__(
            self,
            in_channels: int = 9,
            hidden_channels: int = 32,
            dropout: float = 0.3,
    ):
        super().__init__()

        self.conv1 = GCNConv(
            in_channels,
            hidden_channels,
        )

        self.conv2 = GCNConv(
            hidden_channels,
            hidden_channels,
        )

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(
            in_channels + 2 * hidden_channels,
            1,
        )

    def forward(self, x, edge_index):

        # First graph convolution layer
        h1 = self.conv1(x, edge_index)
        h1 = F.relu(h1)
        h1 = self.dropout(h1)

        # Second graph convulation layer
        h2 = self.conv2(h1, edge_index)
        h2 = F.relu(h2)
        h2 = self.dropout(h2)

        # Preserve original features and learned embeddings
        combined = torch.cat(
            [x, h1, h2],
            dim = 1,
        )

        # Produce one logit per transaction
        logits = self.classifier(combined)
        
        return logits.squeeze(-1)

def prepare_gnn_data(graph):
    """Prepare graph data with engineered node features."""

    data = to_pyg_data(graph)

    data.x = torch.from_numpy(
        extract_graph_features(graph)
    )
    return data

@torch.no_grad()
def predict_probabilities(model, data):
    """Generate fraud probability scores."""
    model.eval()

    logits = model(
        data.x,
        data.edge_index,
    )

    return torch.sigmoid(logits).cpu().numpy()