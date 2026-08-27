"""
Calendar tool. Generates a 'Google Calendar - Add Event' link.
This avoids needing OAuth setup for a first version.
For full two-way sync (reading/editing existing events), Google Calendar
API with OAuth would be needed separately.
"""

import urllib.parse
from datetime import datetime
from langchain_core.tools import tool


@tool
def create_calendar_event(
    title: str,
    start_datetime: str,
    end_datetime: str,
    description: str = "",
) -> str:
    """
    Generate a Google Calendar link to add an event.
    start_datetime and end_datetime must be in format: YYYY-MM-DDTHH:MM
    Example: 2026-08-05T14:00

    Use this when the user wants to schedule a meeting, reminder, or event.
    """
    try:
        start_fmt = datetime.strptime(start_datetime, "%Y-%m-%dT%H:%M").strftime("%Y%m%dT%H%M%S")
        end_fmt = datetime.strptime(end_datetime, "%Y-%m-%dT%H:%M").strftime("%Y%m%dT%H%M%S")

        params = {
            "action": "TEMPLATE",
            "text": title,
            "dates": f"{start_fmt}/{end_fmt}",
            "details": description,
        }
        url = "https://calendar.google.com/calendar/render?" + urllib.parse.urlencode(params)

        return f"Calendar event ready. Click to add it to Google Calendar: {url}"
    except Exception as e:
        return f"Failed to create calendar event: {str(e)}"