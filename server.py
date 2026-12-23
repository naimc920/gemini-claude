import os

from fastmcp import FastMCP
from google import genai

SECRET = os.environ["MCP_SECRET"]          # parte secreta de la URL
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

mcp = FastMCP("Gemini")


@mcp.tool
def preguntar_a_gemini(pregunta: str) -> str:
    """Envía una pregunta a Google Gemini y devuelve su respuesta."""
    respuesta = client.models.generate_content(model=MODEL, contents=pregunta)
    return respuesta.text or "Gemini no devolvió texto."


if __name__ == "__main__":
    mcp.run(
        transport="http",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        path=f"/{SECRET}/mcp",
    )
