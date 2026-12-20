from langchain_tavily import TavilySearch
from langchain_google_community import GooglePlacesTool, GooglePlacesAPIWrapper

from utils.context_compactor import compact_google_places, compact_tavily_result


# -----------------------------
# Google Places
# -----------------------------
class GooglePlaceSearchTool:
    def __init__(self, api_key: str):
        self.places_wrapper = GooglePlacesAPIWrapper(gplaces_api_key=api_key)
        self.places_tool = GooglePlacesTool(api_wrapper=self.places_wrapper)

    def attractions(self, place: str) -> str:
        raw = self.places_tool.run(f"Top tourist attractions in {place}")
        return compact_google_places(raw)

    def restaurants(self, place: str) -> str:
        raw = self.places_tool.run(f"Top restaurants and eateries in {place}")
        return compact_google_places(raw)

    def activities(self, place: str) -> str:
        raw = self.places_tool.run(f"Popular activities in {place}")
        return compact_google_places(raw)

    def transportation(self, place: str) -> str:
        raw = self.places_tool.run(f"Local transportation in {place}")
        return compact_google_places(raw)

    # Aliases used by place_search_tool.py
    def google_search_attractions(self, place: str) -> str:
        return self.attractions(place)

    def google_search_restaurants(self, place: str) -> str:
        return self.restaurants(place)

    def google_search_activity(self, place: str) -> str:
        return self.activities(place)

    def google_search_transportation(self, place: str) -> str:
        return self.transportation(place)


# -----------------------------
# Tavily (Web Search)
# -----------------------------
class TavilyPlaceSearchTool:
    def __init__(self):
        self.tool = TavilySearch(topic="general", include_answer="basic", max_results=3)

    def _query(self, query: str) -> str:
        """Return a compact, factual summary stripped of URLs and raw dict metadata."""
        result = self.tool.invoke({"query": query})
        return compact_tavily_result(result)

    def attractions(self, place: str) -> str:
        return self._query(f"Top tourist attractions in {place}")

    def restaurants(self, place: str) -> str:
        return self._query(f"Best restaurants and local food in {place}")

    def activities(self, place: str) -> str:
        return self._query(f"Best activities and experiences in {place}")

    def transportation(self, place: str) -> str:
        return self._query(f"Local transportation options in {place}")
