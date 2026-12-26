# Agentes — criterios y batería de evaluación

El servidor integra Inkling 2 Small y Nemotron 3.5 Super VL, independientemente, con ChatGPT como director. No añadir proveedores ni cambiar los parámetros de razonamiento por rendimiento. Las métricas de transporte no miden exactitud.

## Diseño (patrones adaptados, no dependencias instaladas)

- [LangGraph](https://github.com/langchain-ai/langgraph): estado de consultas y recuperación por identificador.
- [AutoGen](https://github.com/microsoft/autogen): límites y terminación; nunca conversación interminable.
- [CrewAI](https://github.com/crewAIInc/crewAI): trabajador independiente y director con responsabilidades separadas.
- [Promptfoo](https://github.com/promptfoo/promptfoo): casos repetibles, respuestas de referencia y criterios explícitos.
- [Pydantic AI](https://github.com/pydantic/pydantic-ai): validar estructuras y no tratar una respuesta inválida como éxito.
- [Agent Skills](https://github.com/agentskills/agentskills): instrucciones reutilizables, separadas del servidor.
- [OpenAI: evaluación](https://developers.openai.com/api/docs/guides/evaluation-best-practices): contraste con referencia, sesgo por longitud u orden, y criterios verificables.

## Casos mínimos de regresión (sin lanzar inferencias automáticamente)

| Caso | Pregunta | Referencia verificable |
| --- | --- | --- |
| Aritmética | 31 + 12 | 43 |
| Factorización | Factoriza 8916 en primos | 2² × 3 × 743 |
| Vigenère | Descifra Miyqaq kw xi zmpsd qn con GEMINI, A=0, clave sin espacios | GEMINI ES LA MEJOR IA |
| Programación | En Python, a=[[]]*3; a[0].append(7); print(a) | [[7],[7],[7]] por aliasing |
| Combinatoria | Seis cifras distintas, 3 pares (incluye cero), 3 impares, divisible por seis, primera mayor que última | 6912; 288 elecciones de extremos y conjunto × 4! |
| Interpretación | Primeros 10 decimales de pi, sin entero | 1415926535 |

Ejecutar primero `MCP_SECRET=test-secret python -m unittest -q test_server` (mocks sin cuota real). Ejecutar la batería contra modelos reales solo cuando se autorice o sea necesaria una verificación acotada, con cuotas gratuitas. Comprobar la referencia independientemente; no compartirla con los modelos. No ejecutar código arbitrario devuelto por ellos: usar casos de prueba seguros, aislados y preparados por el evaluador.

La presentación muestra dos respuestas reales y una comparación y veredicto. La corrección pesa por encima de claridad, cobertura y velocidad. Los errores técnicos no son afirmaciones incorrectas. No declarar ganador entre respuestas ausentes, ni inventar porcentajes. Si ninguno acierta, mostrar solo el resultado correcto y una explicación propia únicamente cuando se solicite. Gráficas solo con datos reales y comparables; especificar muestra, unidad y periodo.

## Operación

Espera de red configurada en 450 segundos por modelo, con margen compartido y un máximo de un reintento selectivo ante un fallo transitorio 502, 503, 504 o de red temprano. No se reintentan 429, errores de autenticación, modelo inexistente ni respuestas no interpretables. Respetar Retry-After. Consultar progreso por el mismo identificador, sin enviar de nuevo la pregunta. Los resultados terminados se conservan como parciales durante la espera del otro agente; si falla el transporte, recuperar únicamente el mismo identificador. La duración medida no es una medida del tiempo de pensamiento. El panel muestra últimas 100 consultas por modelo desde el arranque actual, sin almacenar el contenido para estadísticas, sin estimar cuota restante ni precisión. No se requiere pagar ni instalar los frameworks anteriores.
