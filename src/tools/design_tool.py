"""
Design helper tool. Generates direct links to Canva and Figma
for the user's design need, since neither offers a simple no-OAuth
API for auto-generating designs.
"""

import urllib.parse
from langchain_core.tools import tool


@tool
def get_design_links(design_type: str) -> str:
    """
    Generate helpful Canva and Figma links for a design request.
    design_type examples: "poster", "resume", "instagram post", "logo"
    Use this when the user wants to create a design, mockup, poster, etc.
    """
    query = urllib.parse.quote(design_type)
    canva_url = f"https://www.canva.com/templates/?query={query}"
    figma_url = f"https://www.figma.com/community/search?resource_type=files&query={query}"

    return (
        f"Here are some starting points for your '{design_type}' design:\n"
        f"Canva templates: {canva_url}\n"
        f"Figma community templates: {figma_url}"
    )