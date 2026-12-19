import os
from typing import List
from dotenv import load_dotenv
from langchain.tools import tool

from utils.place_info import GooglePlaceSearchTool, TavilyPlaceSearchTool


class PlaceSearchTool:
    def __init__(self):
        load_dotenv()

        self.google_api_key = os.environ.get("GPLACES_API_KEY")
        self.google_places_search = GooglePlaceSearchTool(self.google_api_key)
        self.tavily_search = TavilyPlaceSearchTool()

        self.place_search_tool_list = self._setup_tools()

    def _search_with_fallback(
        self, label: str, place: str, google_fn, tavily_fn
    ) -> str:
        """Try Google Places first and fall back to Tavily on empty result or error."""
        try:
            result = google_fn(place)
            if result:
                return f"{label} in {place} (Google):\n{result}"
            tavily_result = tavily_fn(place)
            return f"{label} in {place} (Tavily):\n{tavily_result}"
        except Exception as e:
            tavily_result = tavily_fn(place)
            return (
                f"Google failed due to {e}.\n"
                f"{label} in {place} (Tavily):\n{tavily_result}"
            )

    def _setup_tools(self) -> List:
        """Setup all tools for the place search tool"""

        @tool
        def search_attractions(place: str) -> str:
            """Search attractions of a place"""
            return self._search_with_fallback(
                "Attractions",
                place,
                self.google_places_search.google_search_attractions,
                self.tavily_search.attractions,
            )

        @tool
        def search_restaurants(place: str) -> str:
            """Search restaurants of a place"""
            return self._search_with_fallback(
                "Restaurants",
                place,
                self.google_places_search.google_search_restaurants,
                self.tavily_search.restaurants,
            )

        @tool
        def search_activities(place: str) -> str:
            """Search activities of a place"""
            return self._search_with_fallback(
                "Activities",
                place,
                self.google_places_search.google_search_activity,
                self.tavily_search.activities,
            )

        @tool
        def search_transportation(place: str) -> str:
            """Search transportation of a place"""
            return self._search_with_fallback(
                "Transportation",
                place,
                self.google_places_search.google_search_transportation,
                self.tavily_search.transportation,
            )

        return [
            search_attractions,
            search_restaurants,
            search_activities,
            search_transportation,
        ]
