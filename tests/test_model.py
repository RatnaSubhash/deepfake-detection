import pytest
import torch
import torch.nn.functional as F

from funet.model import FUSIONS, FuNet, GraphConv, knn_adjacency, normalise, to_patches


def test_patches_are_the_image_tiles_in_reading_order():
    image = torch.arange(3 * 64 * 96).float().view(1, 3, 64, 96)
    patches = to_patches(image)
    assert patches.shape == (1, 6, 3072)
    assert torch.equal(patches[0, 4].view(3, 32, 32), image[0, :, 32:64, 32:64])


def test_each_patch_links_to_its_most_similar_patches_and_not_to_itself():
    x = torch.randn(2, 20, 8)
    a = knn_adjacency(x, k=5)
    assert (a.sum(2) == 5).all() and (a.diagonal(dim1=1, dim2=2) == 0).all()
    similarity = F.cosine_similarity(x[0, 3], x[0], dim=1)
    similarity[3] = -2
    assert set(a[0, 3].nonzero().flatten().tolist()) == set(similarity.topk(5).indices.tolist())


def test_small_graphs_become_complete():
    assert (knn_adjacency(torch.randn(1, 4, 8), k=9)[0] == 1 - torch.eye(4)).all()


def test_graph_layer_matches_torch_geometric():
    GCNConv = pytest.importorskip("torch_geometric.nn").GCNConv
    ours, theirs = GraphConv(16, 24), GCNConv(16, 24)
    theirs.load_state_dict({"lin.weight": ours.lin.weight, "bias": ours.bias + 0.5})
    ours.bias.data += 0.5
    x = torch.randn(1, 49, 16)
    a = knn_adjacency(x)
    target, source = a[0].nonzero().T  # torch_geometric sends messages from row 0 to row 1
    expected = theirs(x[0], torch.stack([source, target]))
    assert torch.allclose(ours(x, normalise(a))[0], expected, atol=1e-5)


@pytest.mark.parametrize("fusion", FUSIONS)
def test_every_variant_runs_and_all_its_weights_learn(fusion):
    model = FuNet(fusion, dropout=0.0)
    out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 2)
    out.square().sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_faces_in_a_batch_do_not_affect_each_other():
    model = FuNet("add").eval()
    x = torch.randn(3, 3, 64, 64)
    assert torch.allclose(model(x)[1:2], model(x[1:2]), atol=1e-5)
