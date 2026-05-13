"""Tests for GeometricVerifier pairwise model.

Tests use synthetic images to avoid dependency on real datasets.
OpenCV is a hard dependency for this model.
"""
import numpy as np
import pytest
import torch
from torch import Tensor

cv2 = pytest.importorskip("cv2", reason="opencv-python not installed")

from oml.models.meta.geo_verifier import GeometricVerifier  # noqa: E402


def make_random_image_tensor(h: int = 64, w: int = 64) -> Tensor:
    """Create a random float [0,1] image tensor [C, H, W]."""
    return torch.rand(3, h, w)


def make_synthetic_image_with_features(h: int = 128, w: int = 128) -> Tensor:
    """Create a synthetic image with corners/edges that SIFT can detect."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Draw rectangles to create detectable corners
    for x, y in [(10, 10), (50, 10), (10, 50), (80, 80), (30, 70)]:
        img[y : y + 20, x : x + 20] = 200
    tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    return tensor


class TestGeometricVerifierInit:
    def test_sift_init(self) -> None:
        model = GeometricVerifier(descriptor="sift")
        assert model.descriptor == "sift"

    def test_orb_init(self) -> None:
        model = GeometricVerifier(descriptor="orb")
        assert model.descriptor == "orb"

    def test_invalid_descriptor_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown descriptor"):
            model = GeometricVerifier(descriptor="invalid")
            # Error raised on first use since detector built lazily
            x = make_random_image_tensor()
            model.forward(x.unsqueeze(0), x.unsqueeze(0))


class TestGeometricVerifierForward:
    def test_output_shape_batch_1(self) -> None:
        model = GeometricVerifier(descriptor="sift")
        x = make_random_image_tensor().unsqueeze(0)  # [1, 3, 64, 64]
        out = model.forward(x, x)
        assert out.shape == (1,), f"Expected (1,), got {out.shape}"

    def test_output_shape_batch_4(self) -> None:
        model = GeometricVerifier(descriptor="sift")
        x = torch.stack([make_random_image_tensor() for _ in range(4)])  # [4, 3, 64, 64]
        out = model.forward(x, x)
        assert out.shape == (4,)

    def test_output_dtype_is_float32(self) -> None:
        model = GeometricVerifier(descriptor="sift")
        x = make_random_image_tensor().unsqueeze(0)
        out = model.forward(x, x)
        assert out.dtype == torch.float32

    def test_scores_are_nonpositive(self) -> None:
        """Scores must be <= 0 (negative inlier count)."""
        model = GeometricVerifier(descriptor="sift")
        x = make_synthetic_image_with_features().unsqueeze(0)
        out = model.forward(x, x)
        assert (out <= 0).all(), f"Expected non-positive scores, got {out}"

    def test_identical_images_score_lower_than_random(self) -> None:
        """Same image matched against itself should have a lower (better) score
        than two completely different random images (more inliers = more negative)."""
        model = GeometricVerifier(descriptor="sift")
        img = make_synthetic_image_with_features().unsqueeze(0)
        rand1 = make_random_image_tensor().unsqueeze(0)
        rand2 = make_random_image_tensor().unsqueeze(0)

        score_same = model.forward(img, img).item()
        score_diff = model.forward(rand1, rand2).item()

        # Same image → more inliers → more negative score
        assert score_same <= score_diff, (
            f"Expected score_same ({score_same}) <= score_diff ({score_diff})"
        )

    def test_orb_descriptor(self) -> None:
        model = GeometricVerifier(descriptor="orb")
        x = make_random_image_tensor().unsqueeze(0)
        out = model.forward(x, x)
        assert out.shape == (1,)

    def test_predict_equals_forward(self) -> None:
        """predict() must return same result as forward() (no training activation)."""
        model = GeometricVerifier(descriptor="sift")
        x1 = make_random_image_tensor().unsqueeze(0)
        x2 = make_random_image_tensor().unsqueeze(0)
        assert torch.allclose(model.forward(x1, x2), model.predict(x1, x2))

    def test_no_features_returns_zero(self) -> None:
        """Solid-color image has no keypoints → inlier count = 0 → score = 0.0."""
        model = GeometricVerifier(descriptor="sift")
        blank = torch.zeros(1, 3, 64, 64)
        out = model.forward(blank, blank)
        assert out[0].item() == 0.0, f"Expected 0.0 for blank image, got {out[0].item()}"