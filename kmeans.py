"""Lloyd K-Means with squared-distance seeding and multiple restarts."""

import numpy as np
from sklearn.utils.validation import check_array, check_is_fitted


def squared_distances(samples, sample_norms, cluster_centers):
    distances = sample_norms[:, None] + np.sum(cluster_centers**2, axis=1)
    distances -= 2 * (samples @ cluster_centers.T)  # expand squared euclidean distance without an n × k × d array
    return np.maximum(distances, 0, out=distances)  # remove negative roundoff near zero


class CustomKMeans:
    def __init__(self, n_clusters, max_iter=100, n_init=5, random_state=142):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.n_init = n_init
        self.random_state = random_state

    def _initialize_centers(self, samples, sample_norms, rng):
        centers = np.empty((self.n_clusters, samples.shape[1]))
        centers[0] = samples[rng.integers(len(samples))]
        nearest = squared_distances(samples, sample_norms, centers[:1])[:, 0]
        for center_id in range(1, self.n_clusters):
            total = nearest.sum()
            probabilities = nearest / total if total > 0 else None  # fall back to uniform sampling when all distances vanish
            centers[center_id] = samples[rng.choice(len(samples), p=probabilities)]
            newest = squared_distances(samples, sample_norms, centers[center_id:center_id + 1])
            np.minimum(nearest, newest[:, 0], out=nearest)
        return centers

    def fit(self, X):
        samples = check_array(X, dtype=np.float64)
        if not 1 <= self.n_clusters <= len(samples) or min(self.max_iter, self.n_init) < 1:
            raise ValueError("Require 1 <= n_clusters <= sample count and positive iteration/restart counts.")
        sample_norms = np.sum(samples**2, axis=1)
        rng = np.random.default_rng(self.random_state)
        best_inertia = np.inf
        sample_ids = np.arange(len(samples))

        for _ in range(self.n_init):
            centers = self._initialize_centers(samples, sample_norms, rng)
            previous_labels = None
            for iteration in range(1, self.max_iter + 1):
                distances = squared_distances(samples, sample_norms, centers)
                labels = distances.argmin(axis=1)
                if np.array_equal(labels, previous_labels):
                    break
                counts = np.bincount(labels, minlength=self.n_clusters)
                new_centers = np.zeros_like(centers)
                np.add.at(new_centers, labels, samples)  # accumulate feature sums by assigned cluster
                occupied = counts > 0
                new_centers[occupied] /= counts[occupied, None]
                empty_count = np.count_nonzero(~occupied)
                if empty_count:
                    nearest = distances[sample_ids, labels]
                    farthest = np.argsort(-nearest, kind="stable")[:empty_count]
                    new_centers[~occupied] = samples[farthest]  # reseed empty clusters at poorly represented samples
                centers = new_centers
                previous_labels = labels if not empty_count else None

            distances = squared_distances(samples, sample_norms, centers)
            labels = distances.argmin(axis=1)  # refresh labels after the last centroid update
            inertia = float(distances[sample_ids, labels].sum())
            if inertia < best_inertia:
                best_inertia = inertia
                self.cluster_centers_ = centers
                self.labels_ = labels
                self.inertia_ = inertia
                self.n_iter_ = iteration
        return self

    def predict(self, X):
        check_is_fitted(self, "cluster_centers_")
        samples = check_array(X, dtype=np.float64)
        if samples.shape[1] != self.cluster_centers_.shape[1]:
            raise ValueError("X must have the same number of features used during fit.")
        sample_norms = np.sum(samples**2, axis=1)
        return squared_distances(samples, sample_norms, self.cluster_centers_).argmin(axis=1)
