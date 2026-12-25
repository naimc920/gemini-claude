# Puente privado: Tavily, Nemotron Super VL e Inkling 2 Small

Servidor MCP personal con exactamente dos herramientas. No utiliza Gemini, Kimi ni Nemotron Ultra.

## Variables en Render
- `MCP_SECRET`: conserva la ruta privada existente.
- `TAVILY_API_KEY`: buscador gratuito sin recargas automáticas.
- `NVIDIA_API_KEY`: acceso gratuito a NVIDIA Build.

No suba las claves a GitHub. No se activan servicios de pago.

## Herramientas
- `investigar_en_internet(pregunta)`: busca fuentes web públicas usando Tavily; las consultas de precio actual BTC/USD o BTC/MXN usan una cotización spot pública de Coinbase sin clave adicional. No llama a un modelo de IA. Devuelve URLs y extractos que deben comprobarse.
- `razonar_con_nvidia(pregunta, modelo="super")`: una consulta a Nemotron 3.5 Super VL (`super`) o Inkling 2 Small (`inkling`) para razonar o programar, sin búsqueda web automática.

Cada llamada es independiente. No se envían datos privados o secretos sin permiso. No se realizan reintentos automáticos ni se cambia de proveedor.

Pruebas sin consumo de créditos: `python -m unittest -v test_server`.
