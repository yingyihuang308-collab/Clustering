"""Run the animal and full Newsgroups clustering experiments."""

import argparse
import csv
import json
import tarfile
from pathlib import Path, PurePosixPath

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.metrics.cluster import contingency_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from kmeans import CustomKMeans


HERE = Path(__file__).resolve().parent
SEED = 142
MAX_ITER = 100
N_INIT = 5
TEXT_DIMENSIONS = 50
TEXT_MIN_DF = 5
GMM_REG_COVAR = 1e-5
MODEL_NAMES = ("Custom K-Means", "sklearn K-Means", "Gaussian mixture")


def make_models(n_clusters, covariance_type):
    return (
        CustomKMeans(n_clusters, max_iter=MAX_ITER, n_init=N_INIT, random_state=SEED),
        KMeans(n_clusters=n_clusters, max_iter=MAX_ITER, n_init=N_INIT, random_state=SEED),
        GaussianMixture(
            n_components=n_clusters, covariance_type=covariance_type,
            max_iter=MAX_ITER, n_init=N_INIT, random_state=SEED, reg_covar=GMM_REG_COVAR,
        ),
    )


def run_animals(dataset_path, output_dir):
    animals = np.loadtxt(dataset_path, delimiter=",", skiprows=1)
    scaler = StandardScaler()
    features = scaler.fit_transform(animals)  # give kilograms and centimeters equal marginal scale
    scores = []
    fitted = {}
    for n_clusters in range(2, 9):
        for name, model in zip(MODEL_NAMES, make_models(n_clusters, "full")):
            model.fit(features)
            labels = model.predict(features)
            mixture = isinstance(model, GaussianMixture)
            scores.append({
                "clusters": n_clusters, "model": name,
                "silhouette": float(silhouette_score(features, labels)),
                "inertia": None if mixture else float(model.inertia_),
                "bic": float(model.bic(features)) if mixture else None,
                "converged": bool(model.converged_) if mixture else bool(model.n_iter_ < MAX_ITER),
            })
            fitted[n_clusters, name] = (model, labels)

    selected_counts = {
        name: max((row for row in scores if row["model"] == name),
                  key=lambda row: row["silhouette"])["clusters"]
        for name in MODEL_NAMES[:2]
    }
    selected_counts[MODEL_NAMES[2]] = min(
        (row for row in scores if row["bic"] is not None), key=lambda row: row["bic"]
    )["clusters"]
    profiles = []
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.0), sharex=True, sharey=True, layout="constrained")
    for name, ax in zip(MODEL_NAMES, axes):
        n_clusters = selected_counts[name]
        model, labels = fitted[n_clusters, name]
        centers = model.means_ if isinstance(model, GaussianMixture) else model.cluster_centers_
        centers = scaler.inverse_transform(centers)
        for cluster_id in np.argsort(centers[:, 0]):
            members = animals[labels == cluster_id]
            profiles.append({
                "model": name, "cluster_id": int(cluster_id), "size": len(members),
                "weight_mean": float(members[:, 0].mean()), "length_mean": float(members[:, 1].mean()),
            })
        ax.scatter(*animals.T, c=labels, cmap="tab10", s=9, alpha=.62, linewidths=0)
        ax.scatter(*centers.T, marker="x", c="black", s=38, linewidths=1.3)
        ax.set_title(f"{name} (K={n_clusters})", fontsize=10)
        ax.set_xlabel("Weight (kg)", fontsize=9)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Length (cm)", fontsize=9)
    fig.savefig(output_dir / "animal_clusters.png", dpi=220)
    plt.close(fig)
    return {"samples": len(animals), "scores": scores, "selected_counts": selected_counts, "profiles": profiles}


def post_body(text):
    lines = text.splitlines()
    for row, line in enumerate(lines):
        if not line.strip():
            preserved = [header for header in lines[:row] if ":" not in header]
            return "\n".join(preserved + lines[row + 1:])  # apply the colon rule only before the first blank line
    return "\n".join(line for line in lines if ":" not in line)


def read_posts(archive_path):
    records = []
    with tarfile.open(archive_path, "r|gz") as archive:
        for entry in archive:
            if not entry.isfile():
                continue
            with archive.extractfile(entry) as stream:
                body = post_body(stream.read().decode("latin-1"))  # preserve a reversible mapping for every byte
            records.append((entry.name, body))
    records.sort()  # sort after streaming so gzip can be read in one pass
    return [body for _, body in records], np.asarray([
        PurePosixPath(name).parent.name for name, _ in records
    ])


def group_alignment(groups, labels):
    counts = contingency_matrix(groups, labels)
    fractions = counts / counts.sum(axis=1, keepdims=True)  # estimate the cluster distribution within each group
    similarities = cosine_similarity(fractions)
    rows, cols = np.triu_indices(len(fractions), k=1)
    best = int(similarities[rows, cols].argmax())
    names = np.unique(groups)
    return {
        "nmi": float(normalized_mutual_info_score(groups, labels)),
        "ari": float(adjusted_rand_score(groups, labels)),
        "purity": float(counts.max(axis=0).sum() / len(groups)),
        "mean_group_concentration": float(fractions.max(axis=1).mean()),
        "occupied_clusters": int(counts.shape[1]),
        "closest_groups": [str(names[rows[best]]), str(names[cols[best]])],
        "pair_cosine": float(similarities[rows[best], cols[best]]),
    }


def run_newsgroups(archive_path, n_clusters, output_dir):
    posts, groups = read_posts(archive_path)
    results = []
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0), sharey=True, layout="constrained")
    group_names = np.unique(groups)
    positions = np.arange(len(group_names))
    palette = plt.get_cmap("tab20") if n_clusters <= 20 else plt.get_cmap("hsv", n_clusters)
    shown_ids = set()
    vectorizers = (
        ("Count", CountVectorizer(min_df=TEXT_MIN_DF)),
        ("TF-IDF", TfidfVectorizer(min_df=TEXT_MIN_DF)),
    )
    for (representation, vectorizer), ax in zip(vectorizers, axes):
        sparse_vectors = vectorizer.fit_transform(posts)
        svd = TruncatedSVD(n_components=TEXT_DIMENSIONS, random_state=SEED)
        features = svd.fit_transform(sparse_vectors)  # project the sparse vocabulary into a shared dense input for all models
        print(f"{representation}: {sparse_vectors.shape} -> {features.shape}", flush=True)
        best_nmi = -1
        for name, model in zip(MODEL_NAMES, make_models(n_clusters, "diag")):
            model.fit(features)
            labels = model.predict(features)
            mixture = isinstance(model, GaussianMixture)
            results.append({
                "representation": representation, "model": name, "clusters": n_clusters,
                "vocabulary": int(sparse_vectors.shape[1]), "dimensions": features.shape[1],
                "explained_variance": float(svd.explained_variance_ratio_.sum()),
                "zero_vectors": int(np.count_nonzero(sparse_vectors.getnnz(axis=1) == 0)),
                "converged": bool(model.converged_) if mixture else bool(model.n_iter_ < MAX_ITER),
                "iterations": int(model.n_iter_),
                **group_alignment(groups, labels),
            })
            print(f"  {name}: NMI {results[-1]['nmi']:.3f}", flush=True)
            if results[-1]["nmi"] > best_nmi:
                best_nmi = results[-1]["nmi"]
                best_name = name
                best_counts = contingency_matrix(groups, labels)
                best_ids = np.unique(labels)
        fractions = best_counts / best_counts.sum(axis=1, keepdims=True)
        offsets = np.zeros(len(group_names))
        for cluster_id, widths in zip(best_ids, fractions.T):
            ax.barh(positions, widths, left=offsets, color=palette(int(cluster_id)),
                    height=.78, linewidth=0)
            offsets += widths  # begin the next segment where the current segment ends
        shown_ids.update(best_ids)
        ax.set_xlim(0, 1)
        ax.set_xticks(np.linspace(0, 1, 5))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.tick_params(axis="x", labelsize=8)
        ax.set_title(f"{representation} | {best_name}", fontsize=10)
    axes[0].set_yticks(positions, group_names, fontsize=8)
    axes[0].set_ylim(len(group_names) - .45, -.55)
    fig.legend(
        handles=[Patch(color=palette(int(cluster_id)), label=str(cluster_id))
                 for cluster_id in sorted(shown_ids)],
        loc="outside lower center", ncols=min(10, len(shown_ids)), frameon=False,
        title="Cluster ID (within each model)", fontsize=7, title_fontsize=8,
    )
    fig.savefig(output_dir / "newsgroup_clusters.png", dpi=220)
    plt.close(fig)
    return {"posts": len(posts), "groups": len(np.unique(groups)), "scores": results}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--animals", type=Path, default=HERE / "hw4_dataset.csv")
    parser.add_argument("--newsgroups", type=Path, default=HERE.parent / "twenty+newsgroups" / "20_newsgroups.tar.gz")
    parser.add_argument("--text-clusters", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        findfont("Times New Roman", fallback_to_default=False)
    except ValueError:
        plt.rcParams["font.family"] = "serif"
    else:
        plt.rcParams["font.family"] = "Times New Roman"
    with threadpool_limits(limits=2):
        animals = run_animals(args.animals, args.output_dir)
        newsgroups = run_newsgroups(args.newsgroups, args.text_clusters, args.output_dir)
    results = {
        "settings": {"seed": SEED, "max_iter": MAX_ITER, "n_init": N_INIT,
                     "text_min_df": TEXT_MIN_DF, "gmm_reg_covar": GMM_REG_COVAR},
        "animals": animals, "newsgroups": newsgroups,
    }
    (args.output_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    write_csv(args.output_dir / "animal_scores.csv", animals["scores"])
    write_csv(args.output_dir / "animal_profiles.csv", animals["profiles"])
    write_csv(args.output_dir / "newsgroup_scores.csv", [
        {**row, "closest_groups": " / ".join(row["closest_groups"])} for row in newsgroups["scores"]
    ])


if __name__ == "__main__":
    main()
