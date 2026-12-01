import requests
import os

url = "https://api.openalex.org/works"

params = {
    "api_key": os.getenv("OPENALEX_API_KEY"),
    "search": "artificial intelligence",
    "per_page": 5
}

response = requests.get(url, params=params, timeout=30)

print("Status Code:", response.status_code)

response.raise_for_status()
data = response.json()

print("Total Papers:", data["meta"]["count"])

for paper in data["results"]:
    print(paper["title"])
