"""The study's numerics: UMAP (cosine) to reduce, HDBSCAN (excess of mass) to cluster.

UMAP with a seed runs on one thread, so the result is the same at each run;
about 6 minutes for 64,000 points of 3,072 dimensions. ``compatibility_layout``
keeps the layout of UMAP 0.5, which the study used. HDBSCAN leaves the points
it cannot place as noise (label -1): "no term applies yet", not an error.
"""

from __future__ import annotations

import numpy as np


class UmapHdbscan:
    def reduce(
        self,
        vectors: np.ndarray,
        *,
        dimensions: int,
        neighbours: int,
        min_dist: float,
        seed: int,
    ) -> np.ndarray:
        import umap  # a slow import (numba): only when a run needs it

        if len(vectors) <= neighbours:
            raise ValueError(
                f"UMAP needs more than {neighbours} points; there are {len(vectors)}."
            )
        return umap.UMAP(
            n_components=dimensions,
            n_neighbors=neighbours,
            min_dist=min_dist,
            metric="cosine",
            random_state=seed,
            # A seed makes UMAP run on one thread; say so, not only warn.
            n_jobs=1,
            compatibility_layout=True,
        ).fit_transform(vectors)

    def discover(
        self, points: np.ndarray, min_cluster_size: int
    ) -> tuple[np.ndarray, np.ndarray]:
        from sklearn.cluster import HDBSCAN

        model = HDBSCAN(
            min_cluster_size=min_cluster_size, cluster_selection_method="eom"
        ).fit(points)
        return model.labels_, model.probabilities_
