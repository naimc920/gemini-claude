import logging
import os

from fastmcp import FastMCP
from google import genai
from google.genai import errors, types

SECRET = os.environ["MCP_SECRET"]
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
WEB_SEARCH_ENABLED = os.getenv("GEMINI_ENABLE_WEB_SEARCH", "false").lower() == "true"

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1)),
)
mcp = FastMCP("Gemini")
logger = logging.getLogger(__name__)


def _config(investigar: bool) -> types.GenerateContentConfig:
    # Gemini 3 y 4 admiten niveles de razonamiento; en Gemini 2.5 se usa presupuesto.
    if MODEL.startswith("gemini-2.5"):
        thinking = types.ThinkingConfig(thinking_budget=2048 if investigar else 1024)
    else:
        thinking = types.ThinkingConfig(thinking_level="medium" if investigar else "low")

    return types.GenerateContentConfig(
        thinking_config=thinking,
        tools=[types.Tool(google_search=types.GoogleSearch())] if investigar else None,
    )


def _preguntar(pregunta: str, investigar: bool = False) -> str:
    if not pregunta.strip():
        return "Introduzca una pregunta."
    if investigar and not WEB_SEARCH_ENABLED:
        return (
            "La búsqueda web de Gemini está desactivada para evitar cargos. "
            "Puede consultar el modelo sin búsqueda o habilitar la opción explícitamente "
            "en Render (GEMINI_ENABLE_WEB_SEARCH=true) tras revisar la facturación."
        )

    try:
        # Una única solicitud; nunca reintenta automáticamente una cuota agotada.
        respuesta = client.models.generate_content(
            model=MODEL,
            contents=pregunta,
            config=_config(investigar),
        )
        return respuesta.text or "Gemini no devolvió texto."
    except errors.APIError as exc:
        code = getattr(exc, "code", None)
        logger.warning("Gemini API error: %s", code)
        if code == 429:
            return (
                "ERROR 429 RESOURCE_EXHAUSTED: Gemini alcanzó un límite de uso "
                "o la función de búsqueda no está disponible en su nivel de API. "
                "Revise https://aistudio.google.com/rate-limit."
            )
        if code in (401, 403):
            return "ERROR: Gemini rechazó la clave API o los permisos del proyecto."
        if code == 400:
            return "ERROR 400: Gemini rechazó la configuración de la consulta."
        if code == 503:
            return "ERROR 503: Gemini no está disponible en este momento."
        return f"ERROR: La API de Gemini no completó la consulta (código {code})."
    except Exception as exc:
        logger.warning("Gemini request failed: %s", type(exc).__name__)
        return "ERROR: No se pudo completar la consulta a Gemini."


@mcp.tool
def preguntar_a_gemini(pregunta: str, investigar: bool = False) -> str:
    """Consulta Gemini. Por defecto no busca en Internet; investigar=True solicita
    una búsqueda de Google solo si se habilitó en Render y el usuario la pidió.
    Para comparar información actual sin investigación independiente, envía datos
    públicos y fechados que ya verificaste, explicando su procedencia.
    """
    return _preguntar(pregunta, investigar)


if __name__ == "__main__":
    mcp.run(
        transport="http",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        path=f"/{SECRET}/mcp",
    )
