---
title: "Spectral geometry of the Pāṇinian grammar graph"
abstract: "We construct a weighted similarity graph over the 64 classical Sanskrit phonemes, where edge weights encode Pāṇinian grammatical relations (Śiva-sūtras, pratyāhāra, sandhi, assimilation, and phonetic features). Spectral analysis of the normalized Laplacian reveals an effective diffusion dimension (stable rank) of approximately 20, a distributed eigenvalue spectrum, and only moderate alignment with coarse phonological classes (Adjusted Rand Index ≈ 0.41). These results do not support the hypothesis that the Pāṇinian system embeds into a low‑dimensional space (e.g., the 6‑bit hypercube Q₆), indicating instead a high‑complexity relational network."
---

## Introduction

Pāṇini’s grammar (Aṣṭādhyāyī) encodes a sophisticated system of phonological rules, classes, and transformations. A long‑standing intuition is that the underlying structure might be low‑dimensional, perhaps even a 6‑dimensional hypercube, given the 64 phonemes and the binary‑like nature of certain features (voicing, aspiration, place). Here we test this hypothesis directly by constructing a weighted graph from explicit grammatical relations and examining its spectral geometry.

## Methods

**Phoneme inventory**: 64 *varṇas* from the *Pāṇinīya Śikṣā* (vowels, pluta vowels, stops, semivowels, fricatives, and ayogavāha).

**Weighted graph**: vertices = phonemes; edge weight \(w_{ij}\) = sum of contributions from:

* **Pratyāhāra** (class membership), normalised by class size, weight 5.
* **Phonetic features** (sthāna, prayatna, voicing, aspiration, nasality), weight 6 after normalisation.
* **Direct sandhi** substitution pairs (e.g., k↔g, t↦d), weight 10.
* **Assimilation** rules (e.g., n→ṇ after r), weight 8.
* **Śiva‑sūtra adjacency** (consecutive canonical tokens), weight 2.

The final similarity matrix \(W\) is scaled to \([0,1]\).

**Spectral analysis**:

Compute normalised Laplacian \(L = I - D^{-1/2} W D^{-1/2}\), where \(D\) is the degree matrix.  
Extract eigenvalues \(\lambda_0=0 \le \lambda_1 \le \dots \le \lambda_{63}\).  
Effective dimension (stable rank) = \(\frac{(\sum_{k=1}^{63}\lambda_k)^2}{\sum_{k=1}^{63} \lambda_k^2}\).  
Eigengap analysis and spectral clustering (k‑means on first 6 non‑zero eigenvectors) compared to coarse phonological blocks (vowels / stops / semivowels+fricatives / ayogavāha) via Adjusted Rand Index (ARI).

## Results

First ten eigenvalues of \(L\):
λ₀ = 0.000000
λ₁ = 0.523768
λ₂ = 0.734803
λ₃ = 0.825164
λ₄ = 0.837067
λ₅ = 0.845273
λ₆ = 0.863900
λ₇ = 0.885170
λ₈ = 0.895750
λ₉ = 0.918795

text

- **Stable rank** = 19.71  
- **Largest eigengap** = 0.211 after λ₁ (moderate, no pronounced cut)  
- **ARI** = 0.409  

## Discussion

The stable rank ≈20 indicates that the graph has an effective diffusion dimension of about twenty, i.e., its structure cannot be captured by a handful of coordinates. The absence of a clear eigengap suggests the graph is not strongly clustered, and the modest ARI shows that spectral clusters only partially agree with simple articulation‑based classes. Together, these findings reject the hypothesis that Pāṇinian relations embed into a 6‑bit hypercube Q₆ or any other low‑dimensional Euclidean space.

Instead, the rule‑induced graph exhibits a **high‑complexity relational topology**: many independent modes of diffusion and cross‑connections that go beyond pure articulatory taxonomy. This is a non‑trivial negative result, demonstrating that the grammatical system is richer than a compact combinatorial geometry.

## Conclusion

We have provided a reproducible spectral analysis of the Pāṇinian grammar graph. The effective dimension is ≈20, which falsifies the low‑dimensional (Q₆) embedding conjecture. The code, data, and full results are available at [GitHub repository].

## References

1. Pāṇini. *Aṣṭādhyāyī* (critical edition).  
2. *Pāṇinīya Śikṣā*, verses 4–5.  
3. Whitney, W.D. *Sanskrit Grammar*. Leipzig, 1879.