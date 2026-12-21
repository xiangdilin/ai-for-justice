"""Factorizations and out-of-sample projection for the revised report."""

import numpy as np
from numpy.linalg import pinv
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC


# --- Convex Kernel SSNMF -> written as kernel ssnmf in the paper ---
def convex_kernel_ssnmf(
    K,
    Y=None,
    lambda_reg=0.0,
    rank_k=5,
    max_iter=100,
    tol=1e-5,
    init="kmeans",
    random_state=42,
    return_errors=False,
):
    """
    Kernel Convex SSNMF with optional label regularization and convergence tracking.

    Returns:
        W: (n x k) convex combination matrix
        G: (k x n) nonnegative coefficients
        residuals (optional): list of residuals per iteration (if return_errors=True)
    """

    n = K.shape[0]

    if Y is not None:
        D = K + lambda_reg * (Y @ Y.T)
    else:
        D = K.copy()

    D_pos = (np.abs(D) + D) / 2
    D_neg = (np.abs(D) - D) / 2

    # Initialization
    if init == "kmeans":
        kmeans = KMeans(n_clusters=rank_k, n_init=10, random_state=random_state)
        labels = kmeans.fit_predict(K)
        G = np.zeros((rank_k, n))
        for i in range(n):
            G[labels[i], i] = 1
        G += 0.2
        H = G.T
        nk = H.sum(axis=0)
        D_inv = np.diag(1 / (nk + 1e-10))
        W = H @ D_inv  # shape: (n x k)
    else:
        raise ValueError("Only kmeans initialization is supported")

    # Iterative updates
    prev_residual = np.inf
    residuals = []

    for i in range(max_iter):
        # Update G
        WT = W.T
        WT_D_pos = WT @ D_pos
        WT_D_neg = WT @ D_neg
        WT_D_pos_W = WT @ D_pos @ W
        WT_D_neg_W = WT @ D_neg @ W

        numerator_G = WT_D_pos + (WT_D_neg_W @ G)
        denominator_G = WT_D_neg + (WT_D_pos_W @ G)
        G *= np.sqrt(numerator_G / (denominator_G + 1e-10))

        # Update W
        GTG = G @ G.T
        numerator_W = D_pos @ G.T + D_neg @ W @ GTG
        denominator_W = D_neg @ G.T + D_pos @ W @ GTG
        W *= np.sqrt(numerator_W / (denominator_W + 1e-10))
        W = np.maximum(W, 0)
        G = np.maximum(G, 0)

        # Check convergence
        Z = W @ G
        term1 = np.trace(D)
        term2 = 2 * np.trace(G @ D @ W)
        term3 = np.sum(Z * (D @ Z))
        residual = np.sqrt(term1 - term2 + term3)
        residuals.append(residual)

        if abs(prev_residual - residual) < tol:
            break
        prev_residual = residual

    if return_errors:
        return W, G, residuals
    else:
        return W, G


def one_hot_encode(y, num_classes=None):
    """Encode zero-based integer labels as rows of an indicator matrix."""
    y = np.asarray(y).flatten()
    if num_classes is None:
        num_classes = np.max(y) + 1
    onehot = np.zeros((len(y), num_classes))
    onehot[np.arange(len(y)), y] = 1
    return onehot


def reconstruct_g_test_kernel(K_train, K_test, W_train):
    """
    Approximate G_test from test kernel and trained W.

    Args:
        K_train: (n_train x n_train) RBF/linear kernel on train data
        K_test : (n_test x n_train) kernel between test and train data
        W_train: (n_train x k) convex weights

    Returns:
        G_test: (k x n_test)
    """
    A = K_train @ W_train
    A_dag = pinv(A.T @ A) @ A.T
    return A_dag @ K_test.T


def classify_with_svm(S_train, y_train, S_test, y_test):
    """Return test accuracy for an RBF SVM on column-oriented features."""
    clf = SVC()
    clf.fit(S_train.T, y_train)
    y_pred = clf.predict(S_test.T)
    return accuracy_score(y_test, y_pred)


# Semi-Supervised NMF (SSNMF)


def get_W(X):
    """
    Get the weight matrix where each element is 1 if the corresponding element in X is not NaN,
    and 0 if the corresponding element in X is NaN.
    Parameters:
    - X (numpy.ndarray): data matrix of shape (n_samples, n_features)
    Returns: matrix W
    """
    # Initialize the weight matrix with ones
    W = np.ones_like(X, dtype=int)
    # Set elements to 0 where the corresponding element in X is NaN
    W[np.isnan(X)] = 0
    return W


def get_L(Y):
    """
    Get the weight matrix L for labeling part. Here we used the supervised version since word embeddings have
    no missing labels.
    Parameters:
    - Y (numpy.ndarray): data matrix of shape (n_samples, n_classes)
    Returns: matrix L
    """
    L = np.ones_like(Y, dtype=float)
    return L


def SSNMF(X, Y, r, lam, max_iter=5000):
    """
    Perform SSNMF
    Parameters:
    - X (numpy.ndarray): data matrix of shape (n_samples, n_features)
    - Y (numpy.ndarray): data matrix of shape (n_samples, n_classes)
    - r (int): number of topics
    - lam: regularization parameter
    - max_iter: default is 5000
    Returns:
    - A: basis matrix of X
    - S: feature matrix
    - B: basis matrix of Y
    - E: list of reconstruction errors that can be used later
    """
    rng = np.random.RandomState(10)

    # define matrices and dimensions
    X = np.array(X)  # n documents x m terms
    X = X.T  # m x n
    Y = np.array(Y)  # shape nxk, k classes (k=2)
    Y = Y.T  # k x n
    m = len(X)
    n = len(X[0])
    k = len(Y)
    A = rng.rand(m, r)  # m terms x r topics
    B = rng.rand(k, r)  # k classes x r topics
    S = rng.rand(r, n)  # r topics x n documents
    W = get_W(X)
    L = get_L(Y)  # shape kxn, k classes (k=2)
    E = []

    for i in range(max_iter):
        ST, AT, BT = S.T, A.T, B.T
        AS, BS = A @ S, B @ S
        WXST = (W * X) @ (ST)
        WAS = W * (AS)
        WASST = WAS @ ST
        A_new = A * (WXST / (WASST + 1e-5))  # make sure denom is not 0
        LYST = (L * Y) @ (ST)
        LBSST = np.matmul(L * (BS), ST)
        B_new = B * LYST / (LBSST + 1e-5)
        num = AT @ (W * X) + lam * BT @ (L * Y)
        denom = AT @ WAS + lam * BT @ (L * (BS))
        S_new = S * (num / (denom + 1e-5))
        A, B, S = A_new, B_new, S_new
        if (i + 1) % 100 == 0:
            E.append(np.linalg.norm(X - A_new @ S_new))

    return A, S, B, E


# Convex NMF (CNMF)


def convex_nmf(X, rank_k=5, max_iter=100, tol=1e-5, init="kmeans", random_state=42):
    """Fit Convex NMF to feature-by-sample X for a fixed iteration count. tol is unused."""
    p, n = X.shape
    XtX = X.T @ X
    XtX_pos = (np.abs(XtX) + XtX) / 2
    XtX_neg = (np.abs(XtX) - XtX) / 2

    if init == "kmeans":
        kmeans = KMeans(n_clusters=rank_k, n_init=10, random_state=random_state)
        labels = kmeans.fit_predict(X.T)
        G = np.zeros((n, rank_k))
        for i in range(n):
            G[i, labels[i]] = 1
        G += 0.2
        W = G / (G.sum(axis=0) + 1e-10)
    else:
        raise ValueError("Only 'kmeans' init is implemented.")

    for _ in range(max_iter):
        num_G = XtX_pos @ W + G @ (W.T @ XtX_neg @ W)
        den_G = XtX_neg @ W + G @ (W.T @ XtX_pos @ W) + 1e-10
        G *= np.sqrt(num_G / den_G)

        num_W = XtX_pos @ G + XtX_neg @ W @ (G.T @ G)
        den_W = XtX_neg @ G + XtX_pos @ W @ (G.T @ G) + 1e-10
        W *= np.sqrt(num_W / den_W)

    return W, G.T
