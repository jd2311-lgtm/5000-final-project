from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed-data"
FIGURES = ROOT / "report" / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

papers = pd.read_parquet(DATA / "works_clean.parquet")
history = pd.read_parquet(DATA / "citation_history.parquet")

# Consistent visual style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})

NAVY = "#041E42"
BLUE = "#4678A8"
TEAL = "#299D8F"
GRAY = "#A7B1BC"


def save_figure(fig, filename):
    fig.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close(fig)
    print(f"Saved: {filename}")


# Figure 1: Citation concentration
citations = np.sort(
    papers["cited_by_count"].fillna(0).to_numpy()
)

lorenz = np.insert(
    np.cumsum(citations) / citations.sum(),
    0,
    0
)

population = np.linspace(0, 1, len(lorenz))

gini = 1 - 2 * np.trapz(lorenz, population)

fig, ax = plt.subplots(figsize=(8, 5.5))

ax.plot(
    population, lorenz,
    color=NAVY, linewidth=3,
    label="Observed citation distribution"
)

ax.plot(
    [0, 1], [0, 1],
    linestyle="--", color=GRAY,
    label="Perfect equality"
)

ax.fill_between(
    population, lorenz, population,
    color=BLUE, alpha=0.12
)

ax.set_title("Scientific Attention Is Highly Concentrated")
ax.set_xlabel("Cumulative share of publications")
ax.set_ylabel("Cumulative share of citations")

ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.yaxis.set_major_formatter(PercentFormatter(1))

ax.text(
    0.05, 0.78,
    f"Gini coefficient: {gini:.3f}",
    transform=ax.transAxes,
    color=NAVY,
    fontsize=12,
    fontweight="bold"
)

ax.legend(loc="lower right", frameon=False)

save_figure(fig, "citation_concentration.png")


# Figure 2: Standardized two-year citation outcomes
eligible = papers.loc[
    papers["publication_year"] <= 2023
].copy()

history_ids = set(history["work_id"])

eligible = eligible.loc[
    ~(
        (eligible["cited_by_count"] > 0)
        & (~eligible["work_id"].isin(history_ids))
    )
].copy()

followup = history.merge(
    eligible[["work_id", "publication_year"]],
    on="work_id",
    how="inner"
)

followup["citation_age"] = (
    followup["citation_year"]
    - followup["publication_year"]
)

future_citations = (
    followup.loc[followup["citation_age"].isin([1, 2])]
    .groupby("work_id")["citation_count"]
    .sum()
)

eligible["future_citations_2yr"] = (
    eligible["work_id"]
    .map(future_citations)
    .fillna(0)
)

type_summary = (
    eligible.groupby("publication_type")
    ["future_citations_2yr"]
    .agg(["median", "size"])
    .sort_values("median")
)

fig, ax = plt.subplots(figsize=(8, 4.8))

labels = [
    name.replace("-", " ").title()
    for name in type_summary.index
]

bars = ax.barh(
    labels,
    type_summary["median"],
    color=[
        TEAL if name == "review" else BLUE
        for name in type_summary.index
    ]
)

for bar, (_, row) in zip(
    bars, type_summary.iterrows()
):
    ax.text(
        bar.get_width() + 0.3,
        bar.get_y() + bar.get_height() / 2,
        f'{row["median"]:g} (n={int(row["size"]):,})',
        va="center",
        fontsize=10
    )

ax.set_xlim(0, type_summary["median"].max() * 1.45)
ax.set_title("Citation Impact Varies by Publication Type")
ax.set_xlabel("Median citations in the next two calendar years")

save_figure(fig, "citations_by_publication_type.png")

print("\nPublication type summary:")
print(type_summary)


# Figure 3: Predictive performance comparison
# Previously reported semantic feature ablation results

metrics = [
    "ROC-AUC",
    "Average Precision",
    "Recall",
    "F1 Score"
]

metadata = [0.7680, 0.6163, 0.4666, 0.5474]
metadata_sbert = [0.7551, 0.5871, 0.5925, 0.5665]

x = np.arange(len(metrics))
width = 0.34

fig, ax = plt.subplots(figsize=(9, 5))

bars1 = ax.bar(
    x - width / 2,
    metadata,
    width,
    color=NAVY,
    label="Publication metadata"
)

bars2 = ax.bar(
    x + width / 2,
    metadata_sbert,
    width,
    color=TEAL,
    label="Metadata + semantic information"
)

ax.bar_label(bars1, fmt="%.3f", padding=4, fontsize=9)
ax.bar_label(bars2, fmt="%.3f", padding=4, fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 1)

ax.set_title("More Semantic Information Does Not Always Improve Prediction")
ax.set_ylabel("Performance score")
ax.legend(frameon=False, loc="upper center")

save_figure(fig, "predictive_performance.png")

# Figure 4: Network coverage

network_labels = [
    "Direct citation network",
    "Bibliographic coupling"
]

coverage = np.array([5333, 14597]) / 20000

fig, ax = plt.subplots(figsize=(8, 4.5))

bars = ax.barh(
    network_labels,
    coverage,
    color=[BLUE, TEAL],
    height=0.5
)

ax.bar_label(
    bars,
    labels=[f"{v:.1%}" for v in coverage],
    padding=8,
    fontsize=12,
    fontweight="bold"
)

ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.invert_yaxis()

ax.set_title("Shared References Reveal More Research Connections")
ax.set_xlabel("Share of sampled publications with network links")

save_figure(fig, "network_coverage.png")

# Figure 5: Semantic and network community agreement

metrics = ["ARI", "NMI", "AMI"]

lsa_network = [0.227, 0.418, 0.409]
sbert_network = [0.249, 0.448, 0.439]
lsa_sbert = [0.458, 0.614, 0.611]

x = np.arange(len(metrics))
width = 0.24

fig, ax = plt.subplots(figsize=(9, 5))

comparisons = [
    ("LSA vs. Louvain", lsa_network, BLUE, -width),
    ("SBERT vs. Louvain", sbert_network, TEAL, 0),
    ("LSA vs. SBERT", lsa_sbert, NAVY, width)
]

for label, values, color, offset in comparisons:
    bars = ax.bar(
        x + offset,
        values,
        width,
        color=color,
        label=label
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=4,
        fontsize=9
    )

ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 1)

ax.set_title("Semantic and Citation Structures Are Complementary")
ax.set_ylabel("Clustering agreement score")
ax.legend(frameon=False, loc="upper center")

save_figure(fig, "semantic_network_agreement.png")

print("\nReport figures generated successfully.")
