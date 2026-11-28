"""
SerpAPI adapter — raw SERP results, parsed manually.
Install: pip install google-search-results requests beautifulsoup4
Env var required: SERPAPI_API_KEY
"""

from serpapi import GoogleSearch
import os
import requests
from bs4 import BeautifulSoup


class SerpAPISearch:
    def __init__(self):
        self.api_key = os.environ["SERPAPI_API_KEY"]

    def search(self, query: str, max_results: int = 5) -> list[dict]:
        """
        Returns raw organic results — just title/url/snippet.
        Unlike Tavily, there's no cleaned page content included,
        so you either use the snippet as-is (weaker context) or
        fetch + parse each page yourself (more work, more control).
        """
        params = {
            "engine": "google",
            "q": query,
            "api_key": self.api_key,
            "num": max_results,
        }
        search = GoogleSearch(params)
        raw = search.get_dict()

        results = []
        for r in raw.get("organic_results", [])[:max_results]:
            results.append({
                "title": r.get("title"),
                "url": r.get("link"),
                "content": r.get("snippet", ""),  # short, not full page content
            })
        return results

    def fetch_full_content(self, url: str) -> str:
        """
        SerpAPI doesn't give you page content, only snippets.
        If your Researcher agent needs real content (recommended),
        you have to fetch + strip HTML yourself, e.g.:
        """
        try:
            resp = requests.get(url, timeout=5, headers={"User-Agent": "Mozilla/5.0"})
            soup = BeautifulSoup(resp.text, "html.parser")
            paragraphs = soup.find_all("p")
            return " ".join(p.get_text() for p in paragraphs[:10])
        except Exception:
            return ""


if __name__ == "__main__":
    searcher = SerpAPISearch()
    results = searcher.search("latest advances in retrieval augmented generation")
    for r in results:
        print(r["title"], "-", r["url"])
