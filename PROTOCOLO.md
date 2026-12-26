# Laboratorio de Agentes — protocolo de incorporación

Servicio Render separado y gratuito, rama `laboratorio/pruebas-individuales`. No despliega automáticamente. Producción (Agentes) y monitoreo (Agentes 2.0) no se modifican desde aquí.

## Admisión de un candidato
1. Confirmar en documentación oficial que existe un endpoint gratuito y vigente. Una ficha de catálogo, una versión obsoleta o un endpoint de pago no bastan.
2. Probar primero sin internet, `probar_agente(..., investigar=false)`, con una pregunta pública y una referencia independiente conocida. Verificar primero conectividad y luego, para evaluar capacidad, razonamiento o código no trivial.
3. Probar con internet de manera separada: `probar_agente(..., investigar=true)`. Tavily busca exclusivamente información pública y entrega fuentes al modelo; las claves nunca entran en su contexto. Verificar que sus cifras y citas coincidan con las fuentes.
4. Conservar el identificador de prueba pendiente y recuperar mediante `consultar_prueba(consulta_id)`, sin relanzar solicitudes. Registrar tiempo de pared, estado del proveedor, motivo de fin y tokens si aparecen. No confundir tiempo con pensamiento ni una respuesta recibida con exactitud.
5. No incorporar un candidato a producción si hay un fallo técnico no resuelto o una respuesta incorrecta. Compartir resultados y esperar la decisión de Naim. Nunca activar facturación ni enviar datos sensibles.
6. Si se aprueba un ayudante, diseñar un carril aislado de Inkling: después de tres minutos de espera, puede iniciarse una única consulta al ayudante. Inkling y ayudante solo intercambian respuestas finales que estén disponibles; una inferencia ya iniciada no recibe mensajes en caliente. Nemotron Super VL permanece aislado. Limitar rondas y distinguir colaboraciones reales de sustituciones; no incluir un tercer apartado de respuesta por defecto.
7. Los servicios Free duermen cuando están inactivos y comparten 750 horas mensuales. No mantenerlos despiertos mediante pings. No ofrecer una capacidad o coste no verificado.

## Agente candidato
GLM 5.3 Flash, Z.ai, NVIDIA NIM: https://build.nvidia.com/z-ai/glm-5-3-flash. Endpoint anunciado disponible en la ficha al 26 de diciembre de 2026; la prueba real determina su disponibilidad en la cuenta. El modelo no está incorporado a Agentes en producción.
