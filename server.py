import os
import json
import time
import logging
from typing import Literal
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from http.client import HTTPException
from fastmcp import FastMCP

mcp = FastMCP("Laboratorio de Agentes")
logger = logging.getLogger(__name__)
SECRET = os.environ["MCP_SECRET"]
NVIDIA_KEY = os.getenv("NVIDIA_API_KEY", "").strip()
MODELOS = {"glm": "z-ai/glm-5.3-flash"}

@mcp.tool
def probar_agente(pregunta: str, modelo: Literal["glm"] = "glm") -> str:
    """Prueba individual de un candidato gratuito aprobado. No realiza búsqueda
    web, no accede a producción ni intercambia respuestas entre agentes."""
    if modelo not in MODELOS or not pregunta.strip() or len(pregunta)>12000:
        return json.dumps({"estado":"entrada_invalida"},ensure_ascii=False)
    if not NVIDIA_KEY:
        return json.dumps({"estado":"clave_no_configurada"},ensure_ascii=False)
    payload={"model":MODELOS[modelo],"messages":[{"role":"system","content":"Resuelve la pregunta de forma independiente, concisa, sin inventar información ni solicitar web."},{"role":"user","content":pregunta}],"stream":False,"max_tokens":8192,"temperature":0.5,"top_p":1,"frequency_penalty":0,"presence_penalty":0,"seed":0}
    start=time.monotonic()
    out={"modelo":MODELOS[modelo],"intentos":1}
    try:
        req=Request("https://integrate.api.nvidia.com/v1/chat/completions",data=json.dumps(payload).encode(),headers={"Authorization":"Bearer "+NVIDIA_KEY,"Content-Type":"application/json","Accept":"application/json"})
        with urlopen(req,timeout=80) as response:
            raw=json.loads(response.read(1000000))
        choice=raw["choices"][0]
        answer=choice.get("message",{}).get("content")
        out["motivo_fin"]=choice.get("finish_reason") if isinstance(choice.get("finish_reason"),str) else None
        out["estado"]="respuesta_recibida" if isinstance(answer,str) and answer.strip() else "sin_respuesta_final"
        if out["estado"]=="respuesta_recibida":
            out["respuesta"]=answer
        usage=raw.get("usage")
        if isinstance(usage,dict):
            out["uso_tokens"]={k:v for k,v in usage.items() if k in ("prompt_tokens","completion_tokens","total_tokens") and isinstance(v,int)}
    except HTTPError as exc:
        out.update({"estado":"error_http","codigo":exc.code})
        logger.warning("Error HTTP: %s",exc.code)
    except (URLError,OSError,HTTPException) as exc:
        out.update({"estado":"error_red","tipo":type(exc).__name__})
    except (ValueError,KeyError,IndexError,TypeError):
        out["estado"]="respuesta_no_interpretable"
    except Exception as exc:
        out.update({"estado":"error_interno","tipo":type(exc).__name__})
    out["segundos"]=round(time.monotonic()-start,2)
    return json.dumps(out,ensure_ascii=False)

if __name__ == "__main__":
    mcp.run(transport="http",host="0.0.0.0",port=int(os.getenv("PORT","8000")),path=f"/{SECRET}/mcp")
