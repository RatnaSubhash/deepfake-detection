"""FuNet: a ResNet-18 branch and a patch-graph GCN branch, fused before one linear classifier.

The architecture follows El-Gayar et al., "A novel approach for detecting deep fake videos
using graph neural network", Journal of Big Data 11 (2024), with a ResNet-18 as the CNN.
Everything here is plain PyTorch. The graph layer is tested against torch_geometric's GCNConv.
"""
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet18

PATCH = 32
NEIGHBOURS = 9
WIDTHS = (80, 160, 400, 600)
FUSIONS = ("add", "mul", "cat", "cnn", "gnn")


def to_patches(images: torch.Tensor, patch: int = PATCH) -> torch.Tensor:
    """[B, C, H, W] -> [B, nodes, C * patch * patch], row by row."""
    x = images.unfold(2, patch, patch).unfold(3, patch, patch)
    return x.permute(0, 2, 3, 1, 4, 5).flatten(3).flatten(1, 2)


def knn_adjacency(nodes: torch.Tensor, k: int = NEIGHBOURS) -> torch.Tensor:
    """[B, N, F] -> [B, N, N]; A[b, i, j] = 1 when j is one of the k patches most similar to i."""
    n = nodes.shape[1]
    unit = F.normalize(nodes, dim=2)
    similarity = unit @ unit.transpose(1, 2)
    similarity = similarity.masked_fill(torch.eye(n, dtype=torch.bool, device=nodes.device), -torch.inf)
    nearest = similarity.topk(min(k, n - 1), dim=2).indices
    return torch.zeros_like(similarity).scatter_(2, nearest, 1.0)


def normalise(adjacency: torch.Tensor) -> torch.Tensor:
    """Add self-loops, then D^-1/2 A D^-1/2 (Kipf & Welling)."""
    a = adjacency + torch.eye(adjacency.shape[1], device=adjacency.device, dtype=adjacency.dtype)
    d = a.sum(2).rsqrt()
    return d.unsqueeze(2) * a * d.unsqueeze(1)


class GraphConv(nn.Module):
    """GCN layer on a batch of same-sized dense graphs. Parameter names match GCNConv."""

    def __init__(self, inputs: int, outputs: int):
        super().__init__()
        self.lin = nn.Linear(inputs, outputs, bias=False)
        self.bias = nn.Parameter(torch.zeros(outputs))

    def forward(self, x, a_norm):
        return a_norm @ self.lin(x) + self.bias


class CNNBranch(nn.Module):
    def __init__(self, backbone_weights=None):
        super().__init__()
        self.feature_extractor = nn.Sequential(*list(resnet18(weights=backbone_weights).children())[:-1])
        self.fc = nn.Linear(512, WIDTHS[-1])

    def forward(self, x):
        return self.fc(self.feature_extractor(x).flatten(1))


class GNNBranch(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        sizes = (3 * PATCH * PATCH, *WIDTHS)
        self.mlps = nn.ModuleList(
            nn.Sequential(
                nn.Linear(i, o * 4), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(o * 4, o), nn.ReLU(), nn.Dropout(dropout),
            )
            for i, o in zip(sizes, WIDTHS)
        )
        self.convs = nn.ModuleList(GraphConv(w, w) for w in WIDTHS)
        self.norms = nn.ModuleList(nn.BatchNorm1d(w) for w in WIDTHS)
        self.dropout = nn.Dropout(dropout)

    def forward(self, images):
        x = to_patches(images)
        a_norm = normalise(knn_adjacency(x))
        for mlp, conv, norm in zip(self.mlps, self.convs, self.norms):
            x = conv(mlp(x), a_norm)
            x = self.dropout(F.relu(norm(x.flatten(0, 1)).view_as(x)))
        return x.amax(1)


class FuNet(nn.Module):
    """Output is [B, 2] logits: index 0 = real, index 1 = fake.

    `fusion` is "add", "mul" or "cat" (the paper's FuNet-A, -M and -C), or "cnn" / "gnn"
    to use one branch alone, which is what the ablation compares against.
    """

    def __init__(self, fusion: str = "add", dropout: float = 0.6, backbone_weights=None):
        super().__init__()
        if fusion not in FUSIONS:
            raise ValueError(f"fusion must be one of {FUSIONS}")
        self.fusion = fusion
        self.cnn = CNNBranch(backbone_weights) if fusion != "gnn" else None
        self.gnn = GNNBranch(dropout) if fusion != "cnn" else None
        self.fc = nn.Linear(WIDTHS[-1] * (2 if fusion == "cat" else 1), 2)

    def fuse(self, c, g):
        if self.fusion == "add":
            return c + g
        if self.fusion == "mul":
            return c * g
        if self.fusion == "cat":
            return torch.cat([c, g], 1)
        return c if self.fusion == "cnn" else g

    def forward(self, images):
        c = self.cnn(images) if self.cnn else None
        g = self.gnn(images) if self.gnn else None
        return self.fc(self.fuse(c, g))
