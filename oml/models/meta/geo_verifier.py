from typing import List, Optional, Tuple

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