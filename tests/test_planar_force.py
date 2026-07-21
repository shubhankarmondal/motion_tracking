"""D2.2 unit tests for the Part-2 planar/vertical hand-force model.

Tests the pure force-vector helper MotionTrackingComplianceCommand._planar_vertical_push
on CPU (no sim/GPU). Asserts:
  - planar   -> world-Z == 0, per-hand magnitude == configured budget, direction == azimuth,
                both hands share the azimuth (net horizontal push).
  - vertical -> world-X == world-Y == 0, Z < 0, magnitude == budget.
  - gating   -> masking zeroes inactive envs (same active_force_mask logic as baseline).
  - invalid force_mode raises.

Run:  uv run python tests/test_planar_force.py         (plain, no pytest needed)
  or: uv run python -m pytest tests/test_planar_force.py -q
"""
import math
import torch

from active_adaptation.envs.mdp.commands.motion_tracking import (
    MotionTrackingComplianceCommand as C,
)

ATOL = 1e-5


def test_planar_zero_z_magnitude_and_direction():
    N, K = 16, 2
    mag = torch.rand(N, 1) * 10.0 + 10.0            # U(10,20) N budget
    az = torch.rand(N, 1) * 2 * math.pi - math.pi   # U(-pi,pi)
    f = C._planar_vertical_push("planar", mag, az, K)
    assert f.shape == (N, K, 3)
    # (1) strictly horizontal
    assert torch.allclose(f[..., 2], torch.zeros(N, K), atol=ATOL), "planar force has nonzero Z"
    # (2) per-hand magnitude equals the configured budget
    assert torch.allclose(f.norm(dim=-1), mag.expand(N, K), atol=1e-4), "magnitude != budget"
    # (3) direction equals the sampled azimuth
    assert torch.allclose(f[:, 0, 0], mag[:, 0] * torch.cos(az[:, 0]), atol=1e-4)
    assert torch.allclose(f[:, 0, 1], mag[:, 0] * torch.sin(az[:, 0]), atol=1e-4)
    # (4) both hands share one azimuth -> forces sum to a net horizontal push
    assert torch.allclose(f[:, 0], f[:, 1], atol=ATOL), "hands should share azimuth"


def test_planar_specific_azimuths():
    mag = torch.tensor([[10.0], [10.0]])
    az = torch.tensor([[0.0], [math.pi / 2]])
    f = C._planar_vertical_push("planar", mag, az, 1)   # [2,1,3]
    assert torch.allclose(f[0, 0], torch.tensor([10.0, 0.0, 0.0]), atol=1e-4)   # +X
    assert torch.allclose(f[1, 0], torch.tensor([0.0, 10.0, 0.0]), atol=1e-4)   # +Y


def test_vertical_down_and_magnitude():
    N, K = 12, 2
    mag = torch.rand(N, 1) * 10.0 + 10.0
    az = torch.rand(N, 1)  # must be ignored by vertical
    f = C._planar_vertical_push("vertical", mag, az, K)
    assert f.shape == (N, K, 3)
    assert torch.allclose(f[..., 0], torch.zeros(N, K), atol=ATOL), "vertical X != 0"
    assert torch.allclose(f[..., 1], torch.zeros(N, K), atol=ATOL), "vertical Y != 0"
    assert (f[..., 2] < 0).all(), "vertical force must point down (-Z)"
    assert torch.allclose(f[..., 2], (-mag).expand(N, K), atol=1e-4)
    assert torch.allclose(f.norm(dim=-1), mag.expand(N, K), atol=1e-4)


def test_planar_and_vertical_share_magnitude_distribution():
    # The A/B soundness invariant: same magnitude budget -> identical per-hand |f| for a given mag.
    mag = torch.rand(32, 1) * 10.0 + 10.0
    az = torch.rand(32, 1) * 2 * math.pi - math.pi
    fp = C._planar_vertical_push("planar", mag, az, 2)
    fv = C._planar_vertical_push("vertical", mag, az, 2)
    assert torch.allclose(fp.norm(dim=-1), fv.norm(dim=-1), atol=1e-4), "planar/vertical magnitude mismatch"


def test_gating_zeroes_inactive_envs():
    # Mirrors step(): push_w[~active_force_mask] = 0.0
    N, K = 6, 2
    mag = torch.full((N, 1), 15.0)
    az = torch.zeros(N, 1)
    f = C._planar_vertical_push("planar", mag, az, K).clone()
    active = torch.tensor([True, False, True, False, False, True])
    f[~active] = 0.0
    assert (f[~active] == 0).all(), "inactive envs must have zero force"
    assert (f[active].norm(dim=-1) > 0).all(), "active envs must have nonzero force"


def test_invalid_mode_raises():
    try:
        C._planar_vertical_push("bogus", torch.zeros(2, 1), torch.zeros(2, 1), 2)
    except ValueError:
        return
    raise AssertionError("expected ValueError for invalid force_mode")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} planar-force unit tests passed.")
