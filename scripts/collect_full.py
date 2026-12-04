import os
import json
import time
import requests
from pathlib import Path
from datetime import datetime, timezone

# =========================
# 1. Configuration
# =========================

API_KEY = os.getenv("OPENALEX_API_KEY")
BASE_URL = "https://api.openalex.org/works"

if not API_KEY:
    raise RuntimeError("Missing OpenAlex API key")

YEARS = range(2018, 2026)
SAMPLE_SIZE = 2500
PER_PAGE = 200
SEED = 42

OUTPUT_DIR = Path("data/raw-data/openalex")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

session = requests.Session()

# =========================
# 2. API request with retry
# =========================


def fetch_page(params, max_retries=5):

    for attempt in range(max_retries):

        try:
            response = session.get(
                BASE_URL,
                params=params,
                timeout=60
            )

        except requests.RequestException:
            wait = 2 ** (attempt + 1)
            print(f"Connection error. Retry in {wait}s")
            time.sleep(wait)
            continue

        if response.status_code == 200:
            return response.json()

        if response.status_code in [
            429, 500, 502, 503, 504
        ]:
            wait = 2 ** (attempt + 1)

            retry_after = response.headers.get("Retry-After")
            if retry_after and retry_after.isdigit():
                wait = max(wait, int(retry_after))

            print(f"HTTP {response.status_code}. "
                  f"Retry in {wait}s")

            time.sleep(wait)
            continue

        raise RuntimeError(
            f"OpenAlex HTTP {response.status_code}: "
            f"{response.text[:500]}"
        )

    raise RuntimeError("Maximum retries exceeded")


# =========================
# 3. Collect annual sample
# =========================

def collect_year(year):

    output = OUTPUT_DIR / f"works_{year}.jsonl"
    partial = OUTPUT_DIR / f"works_{year}.partial"

    if output.exists():
        with output.open(encoding="utf-8") as f:
            records = [json.loads(line) for line in f]

        if (
            len(records) == SAMPLE_SIZE
            and len({p["id"] for p in records}) == SAMPLE_SIZE
            and all(p["publication_year"] == year for p in records)
        ):
            print(f"{year}: already completed. Skipping.")
            return

        raise RuntimeError(f"Invalid existing file: {output}")

    papers = {}

    # Restart an unfinished year from page 1
    with partial.open("w", encoding="utf-8") as f:

        page = 1

        while len(papers) < SAMPLE_SIZE:

            params = {
                "api_key": API_KEY,
                "filter": (
                    "primary_topic.subfield.id:1702,"
                    f"publication_year:{year},"
                    "language:en,"
                    "type:article|conference-paper|preprint|review"
                ),
                "sample": SAMPLE_SIZE,
                "seed": SEED,
                "per_page": PER_PAGE,
                "page": page,
                "select": ",".join(FIELDS)
            }

            data = fetch_page(params)
            results = data.get("results", [])

            if not results:
                break

            new_count = 0

            for paper in results:

                paper_id = paper["id"]

                if paper_id not in papers:

                    papers[paper_id] = paper

                    f.write(
                        json.dumps(
                            paper,
                            ensure_ascii=False
                        ) + "\n"
                    )

                    new_count += 1

                if len(papers) >= SAMPLE_SIZE:
                    break

            f.flush()

            print(
                f"{year} | Page {page} | "
                f"Collected {len(papers)}/{SAMPLE_SIZE}"
            )

            if new_count == 0:
                break

            page += 1
            time.sleep(1)

    if len(papers) != SAMPLE_SIZE:
        raise RuntimeError(
            f"{year}: expected {SAMPLE_SIZE}, "
            f"received {len(papers)}"
        )

    partial.replace(output)

    print(f"{year}: completed successfully")


# =========================
# 4. Main pipeline
# =========================

if __name__ == "__main__":

    print("Starting OpenAlex full data collection")
    print("Started:", datetime.now(timezone.utc))

    for year in YEARS:
        collect_year(year)

    print("\n===== FINAL VALIDATION =====")

    all_ids = set()
    total = 0

    for year in YEARS:

        path = OUTPUT_DIR / f"works_{year}.jsonl"

        with path.open(encoding="utf-8") as f:
            records = [json.loads(line) for line in f]

        total += len(records)
        all_ids.update(p["id"] for p in records)

        print(f"{year}: {len(records)} papers")

    print("Total records:", total)
    print("Unique IDs:", len(all_ids))
    print("Duplicate records:", total - len(all_ids))

    print("Finished:", datetime.now(timezone.utc))
