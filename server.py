import os

from fastmcp import FastMCP
from google import genai
from google.genai import types

SECRET = os.environ["MCP_SECRET"]          # parte secreta de la URL
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

mcp = FastMCP("Gemini")

# Búsqueda web + razonamiento ("thinking") antes de responder
config = types.GenerateContentConfig(
    tools=[types.Tool(google_search=types.GoogleSearch())],
    thinking_config=types.ThinkingConfig(thinking_budget=-1),  # piensa lo que necesite
)


@mcp.tool
def preguntar_a_gemini(pregunta: str) -> str:
    """Envía una pregunta a Google Gemini (con búsqueda web y razonamiento) y devuelve su respuesta."""
    try:
        respuesta = client.models.generate_content(
            model=MODEL,
            contents=pregunta,
            config=config,
        )
        return respuesta.text or "Gemini no devolvió texto."
    except Exception as e:
        return f"Ocurrió un error al consultar a Gemini: {e}"


if __name__ == "__main__":
    mcp.run(
        transport="http",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        path=f"/{SECRET}/mcp",
    )
