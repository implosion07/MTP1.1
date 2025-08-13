from typing import List, Tuple, Dict
import numpy as np
from sklearn.cluster import OPTICS, KMeans
from numpy.linalg import norm

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = norm(a)
    nb = norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

def weights_to_vec(weights: List[np.ndarray]) -> np.ndarray:
    return np.concatenate([w.ravel() for w in weights])

def cluster_optics(influence_matrix: np.ndarray) -> Dict[int, int]:
    # Build a symmetric distance matrix where distance = -influence (benefit larger -> closer)
    # We'll use row-wise features: use each client's influence vector as features
    optics = OPTICS(min_samples=2, cluster_method="xi")
    labels = optics.fit_predict(influence_matrix)
    # Map noise (-1) to unique cluster ids
    next_id = (labels.max() + 1) if labels.size else 0
    mapping = {}
    for i, lb in enumerate(labels):
        if lb < 0:
            mapping[i] = next_id
            next_id += 1
        else:
            mapping[i] = int(lb)
    return mapping

def cluster_kmeans(sim_matrix: np.ndarray, k: int) -> Dict[int,int]:
    # Use rows as features
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(sim_matrix)
    return {i:int(l) for i,l in enumerate(labels)}
