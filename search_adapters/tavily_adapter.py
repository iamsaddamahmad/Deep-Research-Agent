"""
Tavily adapter — LLM-ready search.
Install: pip install tavily-python
Env var required: TAVILY_API_KEY
"""

from tavily import TavilyClient
import os


class TavilySearch:
    def __init__(self):
        self.client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

    def search(self, query: str, max_results: int = 5) -> list[dict]:
        """
        Returns a clean list of {title, url, content} dicts —
        already summarized/extracted, ready to hand to an LLM.
        """
        response = self.client.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",   # "basic" is cheaper/faster; "advanced" digs deeper
            include_answer=False,      # we let our own Writer agent synthesize, not Tavily
        )
        return [
            {
                "title": r["title"],
                "url": r["url"],
                "content": r["content"],  # already cleaned/extracted text
            }
            for r in response["results"]
        ]


if __name__ == "__main__":
    searcher = TavilySearch()
    results = searcher.search("latest advances in retrieval augmented generation")
    for r in results:
        print(r["title"], "-", r["url"])
