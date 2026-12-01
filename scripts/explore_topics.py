import requests
import os

api_key = os.getenv("OPENALEX_API_KEY")

url = "https://api.openalex.org/subfields"

params = {
    "api_key": api_key,
    "search": "artificial intelligence",
    "per_page": 20
}

response = requests.get(url, params=params, timeout=30)
response.raise_for_status()

data = response.json()

for item in data["results"]:
    print("ID:", item["id"])
    print("Name:", item["display_name"])
    print("Works Count:", item.get("works_count"))
    print("-" * 50)
