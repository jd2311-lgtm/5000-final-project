import json
import pandas as pd
from pathlib import Path

# 1. Load pilot dataset
path = Path("data/raw-data/pilot_works.jsonl")

with path.open("r", encoding="utf-8") as f:
    papers = [json.loads(line) for line in f]

df = pd.DataFrame(papers)

# 2. Basic information
print("\n===== DATASET OVERVIEW =====")
print("Shape:", df.shape)
print("Unique IDs:", df["id"].nunique())
print("Duplicate IDs:", df["id"].duplicated().sum())
print("Missing IDs:", df["id"].isna().sum())

print("\n===== PUBLICATION YEAR =====")
print(df["publication_year"].value_counts().sort_index())

# 3. Missing and empty values


def is_missing(value):
    if isinstance(value, (list, dict, str)):
        return len(value) == 0
    return pd.isna(value)


quality = pd.DataFrame({
    "missing_count": df.apply(
        lambda col: col.map(is_missing).sum()
    )
})

quality["missing_pct"] = (
    quality["missing_count"] / len(df) * 100
).round(2)

print("\n===== MISSING VALUES =====")
print(quality.sort_values("missing_pct", ascending=False))

# 4. Abstract availability by year
df["has_abstract"] = df["abstract_inverted_index"].map(
    lambda x: isinstance(x, dict) and len(x) > 0
)

print("\n===== ABSTRACT COVERAGE BY YEAR (%) =====")
print(
    (df.groupby("publication_year")["has_abstract"]
     .mean() * 100).round(2)
)

# 5. Publication types and languages
print("\n===== PUBLICATION TYPES =====")
print(df["type"].value_counts(dropna=False))

print("\n===== LANGUAGES =====")
print(df["language"].value_counts(dropna=False))

# 6. Citation statistics
print("\n===== CITATION STATISTICS =====")
print(df["cited_by_count"].describe())

print("\nZero-citation papers:",
      (df["cited_by_count"] == 0).sum())

# 7. Reference network quality
paper_ids = set(df["id"].dropna())

edges = set()
internal_edges = set()

for paper in papers:
    source = paper["id"]

    for target in paper.get("referenced_works") or []:
        if source == target:
            continue

        edges.add((source, target))

        if target in paper_ids:
            internal_edges.add((source, target))

connected_nodes = {
    node for edge in internal_edges for node in edge
}

print("\n===== CITATION NETWORK =====")
print("Sampled papers:", len(paper_ids))
print("Total reference edges:", len(edges))
print("Internal citation edges:", len(internal_edges))
print("Connected sampled papers:", len(connected_nodes))
print("Isolated sampled papers:",
      len(paper_ids - connected_nodes))

print("Unique external referenced papers:",
      len({target for _, target in edges} - paper_ids))

# 8. Primary research topics
print("\n===== TOP 15 PRIMARY TOPICS =====")

primary_topics = df["primary_topic"].map(
    lambda x: x.get("display_name")
    if isinstance(x, dict) else None
)

print(primary_topics.value_counts().head(15))

# 9. Citation history availability
has_history = df["counts_by_year"].map(
    lambda x: isinstance(x, list) and len(x) > 0
)

print("\n===== CITATION HISTORY =====")
print("Papers with citation history:", has_history.sum())
print("Coverage (%):", round(has_history.mean() * 100, 2))
