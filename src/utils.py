#!/usr/bin/env python3
"""
Utility functions for spectral analysis of Paninian grammar graph.
"""

import numpy as np

def stable_rank_from_eigenvalues(eigvals, tol=1e-10):
    """
    Compute the stable rank (effective dimension) from eigenvalues.
    
    Parameters
    ----------
    eigvals : array_like
        Eigenvalues of the normalized Laplacian (excluding λ0 if desired).
    tol : float, optional
        Tolerance for considering eigenvalues as positive.
    
    Returns
    -------
    float
        Stable rank = (sum(λ_i))^2 / sum(λ_i^2).
    """
    pos = np.array(eigvals)[eigvals > tol]
    if len(pos) == 0:
        return 1.0
    return (np.sum(pos) ** 2) / np.sum(pos ** 2)


def normalized_laplacian(W):
    """
    Compute the normalized Laplacian L = I - D^{-1/2} A D^{-1/2}.
    
    Parameters
    ----------
    W : ndarray (n, n)
        Symmetric similarity matrix with non‑negative entries.
    
    Returns
    -------
    L : ndarray (n, n)
        Normalized Laplacian matrix.
    """
    deg = np.sum(W, axis=1)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(deg + 1e-12))
    L = np.eye(len(W)) - D_inv_sqrt @ W @ D_inv_sqrt
    return L


def eigengap_analysis(eigvals, min_gap_index=1):
    """
    Identify the largest eigengap and its position.
    
    Parameters
    ----------
    eigvals : array_like
        Sorted eigenvalues (including λ0).
    min_gap_index : int, optional
        Start looking for gaps from this index (skip first few).
    
    Returns
    -------
    gap_index : int
        Index i such that λ_{i+1} - λ_i is maximal (i ≥ min_gap_index).
    gap_value : float
        The size of the gap.
    """
    gaps = np.diff(eigvals)
    if min_gap_index >= len(gaps):
        return None, 0.0
    gaps_trimmed = gaps[min_gap_index:]
    if len(gaps_trimmed) == 0:
        return None, 0.0
    idx = np.argmax(gaps_trimmed)
    global_idx = min_gap_index + idx
    return global_idx + 1, gaps_trimmed[idx]  # +1 because gaps[i] = λ_{i+1} - λ_i


def save_spectral_results(out_dir, eigvals, stable_rank, ari, coords, true_labels):
    """
    Save eigenvalues, stable rank, ARI, and a spectral embedding plot.
    
    Parameters
    ----------
    out_dir : str
        Output directory (will be created if not exists).
    eigvals : array_like
        Eigenvalues of the normalized Laplacian.
    stable_rank : float
        Computed stable rank.
    ari : float
        Adjusted Rand Index.
    coords : ndarray (n, d)
        Spectral embedding coordinates (first d non‑zero eigenvectors).
    true_labels : array_like
        True labels for colouring.
    """
    import os
    import matplotlib.pyplot as plt
    
    os.makedirs(out_dir, exist_ok=True)
    
    # Save eigenvalues
    with open(os.path.join(out_dir, "eigenvalues.txt"), "w") as f:
        for i, val in enumerate(eigvals):
            f.write(f"{i} {val:.9f}\n")
    
    # Save stable rank and ARI
    with open(os.path.join(out_dir, "stable_rank.txt"), "w") as f:
        f.write(f"{stable_rank:.6f}\n")
    with open(os.path.join(out_dir, "ari.txt"), "w") as f:
        f.write(f"{ari:.6f}\n")
    
    # Plot first two spectral coordinates
    plt.figure(figsize=(6,6))
    plt.scatter(coords[:,0], coords[:,1], c=true_labels, cmap='tab10', s=40)
    plt.title(f"Spectral embedding (2D)\nStable rank = {stable_rank:.2f}, ARI = {ari:.3f}")
    plt.xlabel("ψ₁")
    plt.ylabel("ψ₂")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "spectral_embedding.png"), dpi=150)
    plt.close()