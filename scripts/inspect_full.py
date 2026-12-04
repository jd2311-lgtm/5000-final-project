import json
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw-data/openalex")

# 1. Load all annual datasets
papers = []

for path in sorted(DATA_DIR.glob("works_*.jsonl")):
    with path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    papers.extend(records)
    print(f"Loaded {path.name}: {len(records)} papers")

df = pd.DataFrame(papers)

# 2. Dataset overview
print("\n===== DATASET OVERVIEW =====")
print("Shape:", df.shape)
print("Unique IDs:", df["id"].nunique())
print("Duplicate IDs:", df["id"].duplicated().sum())
print("Missing IDs:", df["id"].isna().sum())

# 3. Validate sampling criteria
print("\n===== SAMPLING VALIDATION =====")

allowed_types = [
    "article",
    "conference-paper",
    "preprint",
    "review"
]

print("Non-English papers:",
      (df["language"] != "en").sum())

print("Invalid publication types:",
      (~df["type"].isin(allowed_types)).sum())

print("Papers outside year range:",
      (~df["publication_year"].between(2018, 2025)).sum())

print("Papers outside AI subfield:",
      sum(
          str((p.get("primary_topic") or {})
              .get("subfield", {}).get("id", ""))
          .rstrip("/").split("/")[-1] != "1702"
          for p in papers
      ))

# 4. Missing values


def is_missing(value):
    if value is None:
        return True
    if isinstance(value, (list, dict, str)):
        return len(value) == 0
    return bool(pd.isna(value))


missing = pd.DataFrame({
    "missing_count": df.apply(
        lambda col: col.map(is_missing).sum()
    )
})

missing["missing_pct"] = (
    missing["missing_count"] / len(df) * 100
).round(2)

print("\n===== MISSING VALUES =====")
print(missing.sort_values(
    "missing_pct", ascending=False
))

# 5. Coverage indicators
df["has_abstract"] = df[
    "abstract_inverted_index"
].map(lambda x: not is_missing(x))

df["has_references"] = df[
    "referenced_works"
].map(lambda x: not is_missing(x))

df["has_history"] = df[
    "counts_by_year"
].map(lambda x: not is_missing(x))

print("\n===== ANNUAL DATA COVERAGE (%) =====")

coverage = df.groupby("publication_year")[
    ["has_abstract", "has_references", "has_history"]
].mean() * 100

print(coverage.round(2))

# 6. Publication types
print("\n===== PUBLICATION TYPES =====")
print(df["type"].value_counts())

# 7. Citation statistics
print("\n===== CITATION STATISTICS =====")
print(df["cited_by_count"].describe())

print("\n===== CITATION STATISTICS BY YEAR =====")
print(
    df.groupby("publication_year")["cited_by_count"]
    .agg(["mean", "median", "max"])
    .round(2)
)

# 8. Citation history validation
print("\n===== CITATION HISTORY VALIDATION =====")

print(pd.crosstab(
    df["cited_by_count"] == 0,
    df["has_history"],
    rownames=["Zero citations"],
    colnames=["Has citation history"]
))

# 9. Citation network
sample_ids = set(df["id"])

total_edges = 0
internal_edges = 0
external_ids = set()
connected_nodes = set()

for paper in papers:

    source = paper["id"]
    references = paper.get("referenced_works") or []

    total_edges += len(references)

    for target in references:
        if target in sample_ids:
            internal_edges += 1
            connected_nodes.update([source, target])
        else:
            external_ids.add(target)

print("\n===== CITATION NETWORK =====")
print("Total reference edges:", total_edges)
print("Internal citation edges:", internal_edges)
print("Connected sampled papers:", len(connected_nodes))
print("Isolated sampled papers:",
      len(sample_ids - connected_nodes))
print("Unique external references:", len(external_ids))

# 10. Citation history coverage
history_years = [
    item["year"]
    for paper in papers
    for item in (paper.get("counts_by_year") or [])
    if "year" in item
]

print("\n===== CITATION HISTORY TIME RANGE =====")

if history_years:
    print("Earliest year:", min(history_years))
    print("Latest year:", max(history_years))

# 11. Final summary
print("\n===== ANALYSIS READINESS =====")
print("Total papers:", len(df))
print("Papers with abstracts:", df["has_abstract"].sum())
print("Papers with references:", df["has_references"].sum())
print("Papers with citation history:", df["has_history"].sum())
