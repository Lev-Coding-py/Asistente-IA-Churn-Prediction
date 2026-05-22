from ai_engine.rag import buscar_contexto
from ai_engine.prompts import SYSTEM_PROMPT
from ai_engine.llm import generar_respuesta


def explicar_cliente(data, prediccion, prob):

    contrato = data["contrato"]
    tenure = data["tenure"]
    seguridad = data["seguridad"]
    soporte = data["soporte"]
    pago = data["pago"]

    query = f"""

    contrato: {contrato}

    tenure: {tenure}

    online_security: {seguridad}

    tech_support: {soporte}

    metodo_pago: {pago}

    

    prediccion: {prediccion}

    probabilidad: {prob}

    """

    contexto = buscar_contexto(query)

    prompt = f"""

{SYSTEM_PROMPT}

CONTEXTO:
{contexto}

DATOS REALES DEL CLIENTE:
{query}

INSTRUCCIONES:

- Explica SOLO usando los datos reales.
- Si el cliente tiene contrato de 2 años,
  NO menciones contrato mensual.
- Si tiene Online Security,
  NO digas que no tiene seguridad.
- Si tiene bajo riesgo,
  dilo claramente.
- No contradigas los datos.

Responde máximo en 5 oraciones.
Texto plano.
Sin viñetas.
Sin símbolos markdown.

"""

    respuesta = generar_respuesta(prompt)

    return respuesta