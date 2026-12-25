# Puente de investigación y razonamiento
Servidor MCP de uso personal para Claude u otros clientes MCP; ChatGPT usa el puente privado asociado.

## Variables de entorno en Render
- `MCP_SECRET`, `GEMINI_API_KEY` y, opcionalmente, `GEMINI_MODEL`: se conservan.
- `TAVILY_API_KEY`: clave de búsqueda web (usar plan gratuito sin recarga automática).
- `EXA_API_KEY`: segunda fuente de búsqueda opcional (usar plan gratuito; no autorizar facturación).
- `NVIDIA_API_KEY`: clave de NVIDIA Build para los endpoints gratuitos de Kimi K3.1 Pro y Nemotron 3 Ultra.

No coloque las claves en GitHub ni en la URL del servidor.

## Herramientas MCP
- `preguntar_a_gemini(pregunta, investigar=false)`: una llamada a Gemini. `investigar=true` recupera fuentes públicas mediante Coinbase (cotización actual de BTC) y, para investigación general, los buscadores configurados. Si el cliente tiene el esquema anterior, el prefijo explícito `[INVESTIGAR_WEB]` activa el modo de investigación.
- `razonar_con_nvidia(pregunta, modelo="kimi")`: selecciona `kimi` o `nemotron`. Realiza una llamada al modelo seleccionado, sin búsqueda web automática.

Las fuentes de investigación se muestran por separado. No envíe información privada al buscador ni secretos a los modelos. Los límites gratuitos pueden variar y los servicios pueden rechazar peticiones al alcanzar su cuota.

## Pruebas
`python -m unittest -v test_server` usa respuestas simuladas y no consume créditos.
