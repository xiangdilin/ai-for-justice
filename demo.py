"""One reproducible Two Moons split, independent of the report's tuning grids."""

import numpy as np
from sklearn.datasets import make_moons
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from factorization import (
    classify_with_svm,
    convex_kernel_ssnmf,
    one_hot_encode,
    reconstruct_g_test_kernel,
)


def run():
    """Fit only on training rows and project unseen samples into the learned basis."""
    X, y = make_moons(n_samples=300, noise=0.3, random_state=42)
    train, test, labels, truth = train_test_split(
        X, y, stratify=y, random_state=42, test_size=0.3
    )
    scaler = StandardScaler().fit(train)
    train, test = scaler.transform(train), scaler.transform(test)
    K = rbf_kernel(train, gamma=1)
    cross = rbf_kernel(test, train, gamma=1)
    W, G = convex_kernel_ssnmf(K, one_hot_encode(labels), lambda_reg=0.5, rank_k=5)
    projected = reconstruct_g_test_kernel(K, cross, W)
    assert projected.shape == (5, len(test)) and np.isfinite(projected).all()
    baseline = SVC(kernel="precomputed").fit(K, labels).score(cross, truth)
    score = classify_with_svm(G, labels, projected, truth)
    print(f"RBF SVM on inputs: {baseline:.1%}")
    print(f"RBF SVM on Kernel SSNMF features: {score:.1%}")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
