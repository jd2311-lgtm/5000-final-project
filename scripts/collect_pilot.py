import requests
import os
import json
import time
from pathlib import Path

API_KEY = os.getenv("OPENALEX_API_KEY")
BASE_URL = "https://api.openalex.org/works"

if not API_KEY:
    raise RuntimeError("Missing OpenAlex API key")

FIELDS = [
    "id",
    "doi",
    "title",
    "abstract_inverted_index",
    "publication_year",
    "publication_date",
    "cited_by_count",
    "counts_by_year",
    "referenced_works",
    "authorships",
    "primary_topic",
    "topics",
    "keywords",
    "primary_location",
    "type",
    "language"
]

all_papers = []

for year in range(2018, 2026):

    params = {
        "api_key": API_KEY,
        "filter": (
            "primary_topic.subfield.id:1702,"
            f"publication_year:{year}"
        ),
        "sample": 64,
        "seed": 42,
        "per_page": 64,
        "select": ",".join(FIELDS)
    }

    response = requests.get(
        BASE_URL,
        params=params,
        timeout=60
    )

    response.raise_for_status()

    papers = response.json()["results"]
    all_papers.extend(papers)

    print(f"{year}: {len(papers)} papers collected")

    time.sleep(1)

# Deduplicate by OpenAlex ID
unique_papers = {
    paper["id"]: paper
    for paper in all_papers
}

# Save raw data
output = Path("data/raw-data/pilot_works.jsonl")
output.parent.mkdir(parents=True, exist_ok=True)

with output.open("w", encoding="utf-8") as f:
    for paper in unique_papers.values():
        f.write(json.dumps(paper, ensure_ascii=False) + "\n")

print(f"\nTotal unique papers: {len(unique_papers)}")
print(f"Saved to: {output}")
