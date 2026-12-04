import json
import math
import pandas as pd
from pathlib import Path

# =========================
# 1. Configuration
# =========================

RAW_DIR = Path("data/raw-data/openalex")
OUT_DIR = Path("data/processed-data")

OUT_DIR.mkdir(parents=True, exist_ok=True)

works = []
edges = []
citation_history = []
work_topics = []
work_authors = []

# =========================
# 2. Helper functions
# =========================


def short_id(value):
    """Convert OpenAlex URL to a short ID."""
    if not value:
        return None
    return value.rstrip("/").split("/")[-1]


def reconstruct_abstract(inverted_index):
    """Reconstruct abstract from OpenAlex inverted index."""
    if not inverted_index:
        return None

    positions = []

    for word, indices in inverted_index.items():
        for index in indices:
            positions.append((index, word))

    positions.sort(key=lambda x: x[0])

    return " ".join(word for _, word in positions)


# =========================
# 3. Process each publication
# =========================

def process_paper(paper):

    work_id = short_id(paper["id"])

    title = paper.get("title")
    abstract = reconstruct_abstract(
        paper.get("abstract_inverted_index")
    )

    references = paper.get("referenced_works") or []
    authorships = paper.get("authorships") or []
    history = paper.get("counts_by_year") or []
    topics = paper.get("topics") or []
    keywords = paper.get("keywords") or []

    primary_topic = paper.get("primary_topic") or {}

    location = paper.get("primary_location") or {}
    source = location.get("source") or {}

    cited_by_count = paper.get("cited_by_count")

    institution_ids = set()
    countries = set()

    for authorship in authorships:

        for institution in (
            authorship.get("institutions") or []
        ):
            if institution.get("id"):
                institution_ids.add(
                    short_id(institution["id"])
                )

        for country in authorship.get("countries") or []:
            countries.add(country)

    # -------------------------
    # A. Core publication table
    # -------------------------

    works.append({
        "work_id": work_id,
        "doi": paper.get("doi"),
        "title": title,
        "abstract": abstract,

        "publication_year": paper.get("publication_year"),
        "publication_date": paper.get("publication_date"),
        "publication_type": paper.get("type"),
        "language": paper.get("language"),

        "cited_by_count": cited_by_count,
        "log_cited_by_count": (
            math.log1p(cited_by_count)
            if cited_by_count is not None else None
        ),

        "has_abstract": bool(abstract),
        "has_references": bool(references),
        "has_citation_history": bool(history),
        "has_authorships": bool(authorships),

        "abstract_word_count": (
            len(abstract.split()) if abstract else None
        ),

        "title_word_count": (
            len(title.split()) if title else None
        ),

        "reference_count": len(set(references)),

        "author_count": (
            len(authorships) if authorships else None
        ),

        "institution_count": (
            len(institution_ids) if authorships else None
        ),

        "country_count": (
            len(countries) if authorships else None
        ),

        "international_collaboration": (
            len(countries) > 1 if countries else None
        ),

        "primary_topic_id": short_id(
            primary_topic.get("id")
        ),

        "primary_topic_name": primary_topic.get(
            "display_name"
        ),

        "primary_topic_score": primary_topic.get("score"),

        "subfield": (
            primary_topic.get("subfield") or {}
        ).get("display_name"),

        "field": (
            primary_topic.get("field") or {}
        ).get("display_name"),

        "source_id": short_id(source.get("id")),
        "source_name": source.get("display_name"),
        "source_type": source.get("type"),

        "keywords": [
            k.get("display_name")
            for k in keywords
            if k.get("display_name")
        ],

        "countries": sorted(countries)
    })

    # -------------------------
    # B. Citation edge table
    # -------------------------

    for ref in set(references):

        target_id = short_id(ref)

        if target_id and target_id != work_id:
            edges.append({
                "source_id": work_id,
                "target_id": target_id
            })

    # -------------------------
    # C. Annual citation history
    # -------------------------

    for item in history:
        citation_history.append({
            "work_id": work_id,
            "citation_year": item.get("year"),
            "citation_count": item.get("cited_by_count")
        })

    # -------------------------
    # D. Topic table
    # -------------------------

    for topic in topics:
        work_topics.append({
            "work_id": work_id,
            "topic_id": short_id(topic.get("id")),
            "topic_name": topic.get("display_name"),
            "topic_score": topic.get("score"),

            "subfield": (
                topic.get("subfield") or {}
            ).get("display_name"),

            "field": (
                topic.get("field") or {}
            ).get("display_name")
        })

    # -------------------------
    # E. Author table
    # -------------------------

    for authorship in authorships:

        author = authorship.get("author") or {}

        institutions = authorship.get("institutions") or []

        work_authors.append({
            "work_id": work_id,
            "author_id": short_id(author.get("id")),
            "author_name": author.get("display_name"),
            "author_position": authorship.get(
                "author_position"
            ),

            "is_corresponding": authorship.get(
                "is_corresponding"
            ),

            "institution_ids": [
                short_id(i["id"])
                for i in institutions
                if i.get("id")
            ],

            "institution_names": [
                i["display_name"]
                for i in institutions
                if i.get("display_name")
            ],

            "countries": authorship.get("countries") or []
        })


# =========================
# 4. Read raw data
# =========================

for path in sorted(RAW_DIR.glob("works_*.jsonl")):

    count = 0

    with path.open(encoding="utf-8") as f:

        for line in f:

            paper = json.loads(line)
            process_paper(paper)

            count += 1

    print(f"Processed {path.name}: {count} papers")


# =========================
# 5. Create DataFrames
# =========================

works_df = pd.DataFrame(works)

edges_df = pd.DataFrame(edges).drop_duplicates()

history_df = pd.DataFrame(citation_history)

topics_df = pd.DataFrame(work_topics)

authors_df = pd.DataFrame(work_authors)

works_df["publication_date"] = pd.to_datetime(
    works_df["publication_date"],
    errors="coerce"
)

# Mark internal citation edges

sample_ids = set(works_df["work_id"])

edges_df["is_internal"] = edges_df[
    "target_id"
].isin(sample_ids)


# =========================
# 6. Data validation
# =========================

assert len(works_df) == 20000

assert works_df["work_id"].is_unique

assert works_df["work_id"].notna().all()

assert works_df.groupby(
    "publication_year"
).size().eq(2500).all()

assert edges_df["source_id"].isin(sample_ids).all()

assert history_df["work_id"].isin(sample_ids).all()

assert topics_df["work_id"].isin(sample_ids).all()

assert authors_df["work_id"].isin(sample_ids).all()

print("\nAll validation checks passed.")


# =========================
# 7. Export processed data
# =========================

datasets = {
    "works_clean": works_df,
    "citation_edges": edges_df,
    "citation_history": history_df,
    "work_topics": topics_df,
    "work_authors": authors_df
}

print("\n===== PROCESSED DATASETS =====")

for name, dataset in datasets.items():

    path = OUT_DIR / f"{name}.parquet"

    dataset.to_parquet(
        path,
        index=False,
        compression="snappy"
    )

    size_mb = path.stat().st_size / 1024**2

    print(
        f"{name}: "
        f"{dataset.shape[0]:,} rows, "
        f"{dataset.shape[1]} columns, "
        f"{size_mb:.2f} MB"
    )


# =========================
# 8. Cleaning summary
# =========================

print("\n===== CLEANING SUMMARY =====")

print("Total publications:", len(works_df))

print(
    "Publications with abstracts:",
    works_df["has_abstract"].sum()
)

print(
    "Publications with references:",
    works_df["has_references"].sum()
)

print(
    "Internal citation edges:",
    edges_df["is_internal"].sum()
)

print(
    "Duplicate publication IDs:",
    works_df["work_id"].duplicated().sum()
)

print("\nData cleaning completed successfully.")
