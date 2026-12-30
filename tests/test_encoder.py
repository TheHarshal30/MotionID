import pytest

torch = pytest.importorskip("torch")

from motionid.encoder import IdentityEncoder, infonce_paired


def test_encoder_output_is_unit_128d():
    model = IdentityEncoder(n_joints=22, embed_dim=128)
    model.eval()
    x = torch.randn(4, 90, 22, 3)
    with torch.no_grad():
        z = model(x)
    assert z.shape == (4, 128)
    norms = torch.linalg.norm(z, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_infonce_perfect_pairs_near_zero():
    z = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
    loss = infonce_paired(z, z, temperature=0.07)
    assert float(loss) < 0.05
