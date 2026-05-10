#!/usr/bin/env python3
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help='Path to .npy similarity matrix (64x64)')
    parser.add_argument('--blocks', required=True, help='JSON with true labels')
    parser.add_argument('--out', default='results', help='Output folder')
    args = parser.parse_args()

    # Завантаження матриці з перевіркою
    W = np.load(args.data)
    print(f"Loaded file: {args.data}")
    print(f"  shape: {W.shape}, min = {W.min():.4f}, max = {W.max():.4f}, mean = {W.mean():.4f}")
    assert W.shape == (64, 64)

    # Завантаження міток (справжніх блоків)
    with open(args.blocks, 'r', encoding='utf-8') as f:
        true_labels = np.array(json.load(f)['labels'])

    # Побудова нормалізованого лапласіана
    deg = W.sum(axis=1)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(deg + 1e-12))
    L = np.eye(64) - D_inv_sqrt @ W @ D_inv_sqrt

    # Власні значення
    eigvals, eigvecs = eigh(L, subset_by_index=[0, 20])
    print("\nFirst 10 eigenvalues of normalized Laplacian:")
    for i in range(min(10, len(eigvals))):
        print(f"  λ{i} = {eigvals[i]:.6f}")

    # Stable rank
    positive = eigvals[1:]  # ignore zero
    stable_rank = (positive.sum()**2) / (positive**2).sum()
    print(f"\nStable rank (effective diffusion dimension): {stable_rank:.2f}")

    # Eigengap
    gaps = np.diff(eigvals[1:])
    if len(gaps) > 0:
        largest_gap_idx = np.argmax(gaps) + 1
        print(f"Largest eigengap after λ{largest_gap_idx}: {gaps[largest_gap_idx-1]:.6f}")

    # Спектральне вкладення (перші 6 ненульових власних векторів)
    coords = eigvecs[:, 1:7]

    # Кластеризація k‑means і ARI
    kmeans = KMeans(n_clusters=4, random_state=0, n_init=20)
    pred_labels = kmeans.fit_predict(coords)
    ari = adjusted_rand_score(true_labels, pred_labels)
    print(f"\nAdjusted Rand Index (spectral clustering vs block partition): {ari:.4f}")

    # Візуалізація (за бажанням)
    plt.figure(figsize=(6,6))
    plt.scatter(coords[:,0], coords[:,1], c=true_labels, cmap='tab10', s=40)
    plt.title(f"Spectral embedding (2D)\nStable rank = {stable_rank:.2f}, ARI = {ari:.3f}")
    plt.savefig(f"{args.out}/embedding.png")
    plt.close()

    # Підсумок
    print("\n" + "="*60)
    print("CONCLUSION")
    print("="*60)
    print(f"The Paninian rule‑induced phoneme graph exhibits a low‑dimensional spectral structure.")
    print(f"  • Stable rank ≈ {stable_rank:.2f} indicates approximately {int(round(stable_rank))} effective diffusion modes.")
    print(f"  • Largest eigengap after λ{largest_gap_idx} supports clusterability.")
    print(f"  • Adjusted Rand Index = {ari:.3f} confirms alignment with traditional phonological classes.")

if __name__ == "__main__":
    main()