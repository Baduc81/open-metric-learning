from typing import Any, List, Tuple

import numpy as np
import torch
from torch import Tensor

from oml.interfaces.models import IPairwiseModel


class GeometricVerifier(IPairwiseModel):
    """Pairwise model based on classical Geometric Verification.

    It uses local feature descriptors (SIFT or ORB) with Lowe's ratio test
    and RANSAC homography estimation to count the number of geometric inliers
    between two images. The inlier count serves as a similarity score —
    the higher the count, the more likely the two images depict the same object.

    This is a training-free algorithm (not a neural network), so it can be
    used directly as a ``PairwiseReranker`` without any training step.
    It is especially effective in landmark detection tasks.

    Args:
        descriptor: Local feature descriptor type, either ``"sift"`` or ``"orb"``.
        min_good_matches: Minimum number of matches (after Lowe's ratio test)
            required to attempt RANSAC. Returns score 0 if not met.
        lowe_ratio: Threshold for Lowe's ratio test (default 0.75).
            Lower values are more strict.
        ransac_reproj_threshold: Maximum reprojection error (in pixels) for a
            point to be considered a RANSAC inlier.

    Example::

        from oml.models.meta.geo_verifier import GeometricVerifier
        from oml.retrieval import PairwiseReranker

        verifier = GeometricVerifier(descriptor="sift")
        reranker = PairwiseReranker(pairwise_model=verifier, top_n=5, batch_size=1)
        rr_updated = reranker.process(rr, dataset=val_dataset)

    """

    def __init__(
        self,
        descriptor: str = "sift",
        min_good_matches: int = 4,
        lowe_ratio: float = 0.75,
        ransac_reproj_threshold: float = 5.0,
    ) -> None:
        super().__init__()
        self.descriptor = descriptor
        self.min_good_matches = min_good_matches
        self.lowe_ratio = lowe_ratio
        self.ransac_reproj_threshold = ransac_reproj_threshold

    def _build_detector(self) -> Tuple[Any, Any]:
        """Build OpenCV detector and matcher based on descriptor type."""
        try:
            import cv2
        except ImportError as e:
            raise ImportError(
                "opencv-python is required. Install with: pip install opencv-python"
            ) from e

        if self.descriptor == "sift":
            detector = cv2.SIFT_create()  # type: ignore[attr-defined]
            matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        elif self.descriptor == "orb":
            detector = cv2.ORB_create()  # type: ignore[attr-defined]
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        else:
            raise ValueError(
                f"Unknown descriptor '{self.descriptor}'. Choose 'sift' or 'orb'."
            )
        return detector, matcher

    @staticmethod
    def _tensor_to_gray(x: Tensor) -> np.ndarray:  # type: ignore[type-arg]
        """Convert image tensor [C, H, W] float[0,1] to grayscale uint8 numpy [H, W]."""
        import cv2

        img = x.detach().cpu().permute(1, 2, 0).numpy()
        img = (img * 255.0).clip(0, 255).astype(np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)  # type: ignore[return-value]

    def _count_inliers(self, img1: np.ndarray, img2: np.ndarray) -> float:  # type: ignore[type-arg]
        """Run descriptor matching + RANSAC on a single pair, return inlier count.

        Returns 0.0 if not enough keypoints or matches are found.
        """
        import cv2

        detector, matcher = self._build_detector()
        kp1, des1 = detector.detectAndCompute(img1, None)
        kp2, des2 = detector.detectAndCompute(img2, None)

        if des1 is None or des2 is None:
            return 0.0
        if len(kp1) < self.min_good_matches or len(kp2) < self.min_good_matches:
            return 0.0

        matches = matcher.knnMatch(des1, des2, k=2)

        # Lowe's ratio test
        good: List[Any] = []
        for pair in matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < self.lowe_ratio * n.distance:
                    good.append(m)

        if len(good) < self.min_good_matches:
            return 0.0

        src_pts = np.array([kp1[m.queryIdx].pt for m in good], dtype=np.float32).reshape(-1, 1, 2)
        dst_pts = np.array([kp2[m.trainIdx].pt for m in good], dtype=np.float32).reshape(-1, 1, 2)

        _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, self.ransac_reproj_threshold)

        if mask is None:
            return 0.0

        return float(mask.sum())

    def forward(self, x1: Tensor, x2: Tensor) -> Tensor:
        """Compute pairwise scores for a batch of image pairs.

        ``PairwiseReranker`` ranks by ascending score (like a distance), so we
        return the **negative** inlier count: a high inlier count (= similar
        images) maps to a low (negative) score, which rises to the top.

        Args:
            x1: Query image batch of shape ``[B, C, H, W]``.
            x2: Gallery image batch of shape ``[B, C, H, W]``.

        Returns:
            Tensor of shape ``[B]`` with pairwise scores (negative inlier count).
        """
        scores = []
        for i in range(x1.shape[0]):
            gray1 = self._tensor_to_gray(x1[i])
            gray2 = self._tensor_to_gray(x2[i])
            inliers = self._count_inliers(gray1, gray2)
            scores.append(-inliers)

        return torch.tensor(scores, dtype=torch.float32)

    def predict(self, x1: Tensor, x2: Tensor) -> Tensor:
        """Inference method. Equivalent to ``forward()`` since there is no training."""
        return self.forward(x1, x2)