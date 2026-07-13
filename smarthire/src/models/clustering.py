"""
clustering.py — Job / Role Clustering (UNSUPERVISED discovery module)

Finds natural job families in the job corpus using K-Means on the TF-IDF
vectors, choosing k via the elbow method + silhouette score, then
visualizes clusters with PCA and t-SNE.

Run directly:
    python src/models/clustering.py
"""
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from src.config import (JOB_CORPUS_CLEAN_CSV, JOB_TFIDF_MATRIX_PATH, KMEANS_PATH,
                         PCA_PATH, N_CLUSTERS_RANGE, FIGURES_DIR, RANDOM_STATE)


def choose_k(matrix):
    inertias, silhouettes = [], []
    for k in N_CLUSTERS_RANGE:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(matrix)
        inertias.append(km.inertia_)
        sil = silhouette_score(matrix, labels, sample_size=min(2000, matrix.shape[0]), random_state=RANDOM_STATE)
        silhouettes.append(sil)
        print(f"k={k:2d} | inertia={km.inertia_:10.2f} | silhouette={sil:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(list(N_CLUSTERS_RANGE), inertias, marker="o")
    axes[0].set_title("Elbow Method (Inertia vs k)")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inertia")

    axes[1].plot(list(N_CLUSTERS_RANGE), silhouettes, marker="o", color="darkorange")
    axes[1].set_title("Silhouette Score vs k")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Silhouette score")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "clustering_elbow_silhouette.png", dpi=150)
    plt.close(fig)

    best_k = list(N_CLUSTERS_RANGE)[int(np.argmax(silhouettes))]
    print(f"\nChosen k (best silhouette): {best_k}")
    return best_k


def run_clustering():
    jobs = pd.read_csv(JOB_CORPUS_CLEAN_CSV)
    matrix = joblib.load(JOB_TFIDF_MATRIX_PATH)

    best_k = choose_k(matrix)

    kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
    cluster_labels = kmeans.fit_predict(matrix)
    jobs["cluster"] = cluster_labels
    jobs.to_csv(JOB_CORPUS_CLEAN_CSV, index=False)
    joblib.dump(kmeans, KMEANS_PATH)

    # cluster -> dominant categories & top TF-IDF terms
    print("\nCluster composition (dominant categories):")
    from src.features.text_features import load_vectorizer
    from src.config import JOB_TFIDF_PATH
    vectorizer = load_vectorizer(JOB_TFIDF_PATH)
    terms = np.array(vectorizer.get_feature_names_out())
    centers = kmeans.cluster_centers_
    for c in range(best_k):
        sub = jobs[jobs["cluster"] == c]
        top_cats = sub["category"].value_counts().head(3)
        top_terms = terms[np.argsort(centers[c])[::-1][:8]]
        print(f"  Cluster {c} (n={len(sub)}): dominant categories = {dict(top_cats)}")
        print(f"      top terms: {', '.join(top_terms)}")

    # PCA visualization
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords_pca = pca.fit_transform(matrix.toarray())
    joblib.dump(pca, PCA_PATH)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    scatter = ax.scatter(coords_pca[:, 0], coords_pca[:, 1], c=cluster_labels, cmap="tab20", s=18, alpha=0.8)
    ax.set_title(f"Job Clusters — PCA projection (k={best_k})")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    legend1 = ax.legend(*scatter.legend_elements(), title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
    ax.add_artist(legend1)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "clustering_pca.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # t-SNE visualization (slower, subsampled if corpus is large)
    n_sample = min(750, matrix.shape[0])
    idx = np.random.RandomState(RANDOM_STATE).choice(matrix.shape[0], n_sample, replace=False)
    tsne = TSNE(n_components=2, random_state=RANDOM_STATE, perplexity=30, init="pca")
    coords_tsne = tsne.fit_transform(matrix[idx].toarray())

    fig, ax = plt.subplots(figsize=(8, 6.5))
    scatter = ax.scatter(coords_tsne[:, 0], coords_tsne[:, 1], c=cluster_labels[idx], cmap="tab20", s=18, alpha=0.8)
    ax.set_title(f"Job Clusters — t-SNE projection (k={best_k})")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    legend1 = ax.legend(*scatter.legend_elements(), title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
    ax.add_artist(legend1)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "clustering_tsne.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved KMeans model -> {KMEANS_PATH}")
    print(f"Saved cluster visualizations -> {FIGURES_DIR}")
    return kmeans, jobs


if __name__ == "__main__":
    run_clustering()
