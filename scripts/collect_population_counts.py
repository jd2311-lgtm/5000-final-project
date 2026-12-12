import os
import time
from pathlib import Path

import pandas as pd
import requests

API_KEY = os.environ.get("OPENALEX_API_KEY")

if not API_KEY:
    raise RuntimeError("OPENALEX_API_KEY is not set.")

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "processed-data"

OUTPUT.mkdir(parents=True, exist_ok=True)

URL = "https://api.openalex.org/works"

records = []

with requests.Session() as session:
    for year in range(2018, 2026):

        filters = (
            f"primary_topic.subfield.id:1702,"
            f"publication_year:{year},"
            "language:en,"
            "type:article|conference-paper|preprint|review"
        )

        params = {
            "api_key": API_KEY,
            "filter": filters,
            "per_page": 1
        }

        response = session.get(
            URL,
            params=params,
            timeout=60
        )

        response.raise_for_status()

        count = response.json()["meta"]["count"]

        records.append({
            "publication_year": year,
            "population_count": count
        })

        print(f"{year}: {count:,}")

        time.sleep(1)

population = pd.DataFrame(records)

population["yoy_growth_pct"] = (
    population["population_count"].pct_change() * 100
)

population["retrieved_at_utc"] = (
    pd.Timestamp.now(tz="UTC").isoformat()
)

population.to_csv(
    OUTPUT / "annual_population_counts.csv",
    index=False
)

print("\nPopulation counts saved successfully.")
