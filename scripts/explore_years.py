import requests
import os
import pandas as pd

api_key = os.getenv("OPENALEX_API_KEY")

url = "https://api.openalex.org/works"

params = {
    "api_key": api_key,
    "filter": (
        "primary_topic.subfield.id:1702,"
        "from_publication_date:2018-01-01,"
        "to_publication_date:2025-12-31"
    ),
    "group_by": "publication_year"
}

response = requests.get(url, params=params, timeout=30)
response.raise_for_status()

data = response.json()

df = pd.DataFrame(data["group_by"])

df = df[["key", "count"]]
df.columns = ["year", "paper_count"]

df = df.sort_values("year")

print(df.to_string(index=False))
print("\nTotal Papers:", df["paper_count"].sum())
