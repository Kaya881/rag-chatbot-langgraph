"""
Weather tool using Open-Meteo (free, no API key needed).
"""

import requests
from langchain_core.tools import tool


@tool
def get_weather(city: str) -> str:
    """
    Get the current weather for a given city name.
    Use this when the user asks about weather, temperature, or forecast.
    """
    try:
        # Step 1: geocode city name to lat/lon
        geo_url = "https://geocoding-api.open-meteo.com/v1/search"
        geo_res = requests.get(geo_url, params={"name": city, "count": 1}).json()

        if not geo_res.get("results"):
            return f"Could not find location: {city}"

        location = geo_res["results"][0]
        lat, lon = location["latitude"], location["longitude"]

        # Step 2: fetch weather
        weather_url = "https://api.open-meteo.com/v1/forecast"
        weather_res = requests.get(
            weather_url,
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,wind_speed_10m,relative_humidity_2m",
            },
        ).json()

        current = weather_res["current"]
        return (
            f"Weather in {location['name']}, {location.get('country', '')}: "
            f"{current['temperature_2m']}°C, "
            f"Humidity: {current['relative_humidity_2m']}%, "
            f"Wind: {current['wind_speed_10m']} km/h"
        )
    except Exception as e:
        return f"Failed to fetch weather: {str(e)}"