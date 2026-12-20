import os
from typing import List
from dotenv import load_dotenv
from langchain.tools import tool

from utils.weather import WeatherForecastTool


class WeatherInfoTool:
    def __init__(self):
        load_dotenv()
        self.api_key = os.environ.get("OPENWEATHERMAP_API_KEY")
        self.weather_service = WeatherForecastTool(self.api_key)
        self.weather_tool_list = self._setup_tools()

    def _setup_tools(self) -> List:
        """Setup all tools for the weather forecast tool"""

        @tool
        def get_current_weather(city: str) -> str:
            """Get current weather for a city"""
            data = self.weather_service.get_current_weather(city)

            if not data:
                return f"Could not fetch current weather for {city}"

            return (
                f"Current weather in {city}: "
                f"{data.get('temperature')}°C, "
                f"{data.get('weather')}, "
                f"humidity {data.get('humidity')}%"
            )

        @tool
        def get_weather_forecast(city: str) -> str:
            """Get 5-day daily weather forecast summary for a city"""
            forecast = self.weather_service.get_forecast_weather(city, days=5)

            if not forecast:
                return f"Could not fetch forecast for {city}"

            # Group 3-hour slices into true daily min/max summaries (more accurate & compact)
            by_day: dict[str, list[dict]] = {}
            for item in forecast:
                dt = str(item.get("datetime", ""))
                day = dt.split(" ")[0] if dt else "unknown"
                by_day.setdefault(day, []).append(item)

            summary_lines = []
            for day, items in list(by_day.items())[:5]:
                temps = [i["temperature"] for i in items if isinstance(i.get("temperature"), (int, float))]
                cond = items[len(items) // 2].get("weather", "unknown")
                if temps:
                    summary_lines.append(f"{day}: {min(temps):.0f}-{max(temps):.0f}°C, {cond}")
                else:
                    summary_lines.append(f"{day}: {cond}")

            return f"5-day forecast ({city}):\n" + "\n".join(summary_lines)

        return [get_current_weather, get_weather_forecast]
