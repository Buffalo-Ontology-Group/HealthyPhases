"""The real UMAP and HDBSCAN on small, clearly separate blobs."""

from __future__ import annotations

import numpy as np
import pytest

from phases_v2.term_clustering.adapters.secondary.UmapHdbscan import UmapHdbscan
from phases_v2.term_clustering.domain import normalise


def blobs(n=40, dimension=24):
    rng = np.random.default_rng(0)
    centres = np.eye(dimension)[:3] * 5
    points = np.vstack([c + 0.3 * rng.standard_normal((n, dimension)) for c in centres])
    return normalise(points.astype(np.float32)), np.repeat([0, 1, 2], n)


def test_three_blobs_give_three_clusters_and_the_same_seed_the_same_map():
    vectors, truth = blobs()
    numerics = UmapHdbscan()

    reduced = numerics.reduce(
        vectors, dimensions=5, neighbours=15, min_dist=0.0, seed=42
    )
    again = numerics.reduce(vectors, dimensions=5, neighbours=15, min_dist=0.0, seed=42)
    labels, probabilities = numerics.discover(reduced, 10)

    assert reduced.shape == (120, 5)
    np.testing.assert_allclose(reduced, again)
    assert len(set(labels.tolist()) - {-1}) == 3
    for blob in range(3):
        assert len(set(labels[truth == blob].tolist()) - {-1}) == 1
    assert probabilities.shape == (120,)


def test_points_with_no_dense_region_are_noise():
    rng = np.random.default_rng(1)
    labels, probabilities = UmapHdbscan().discover(rng.uniform(size=(30, 2)), 25)

    assert (labels == -1).all()
    assert (probabilities == 0).all()


def test_too_few_points_for_the_neighbours_are_refused():
    vectors, _ = blobs(n=3)

    with pytest.raises(ValueError, match="more than 15 points"):
        UmapHdbscan().reduce(vectors, dimensions=2, neighbours=15, min_dist=0.1, seed=1)
