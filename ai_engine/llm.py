from openai import OpenAI
from dotenv import load_dotenv

import os


# cargar .env
load_dotenv()


# cliente GROQ
client = OpenAI(

    api_key=os.getenv("GROQ_API_KEY"),

    base_url="https://api.groq.com/openai/v1"
)


def generar_respuesta(prompt):

    response = client.chat.completions.create(

        model="openai/gpt-oss-120b",

        messages=[

            {
                "role": "system",

                "content":
                """
                Eres un analista experto en churn prediction,
                customer retention y telecom analytics.

                Explica de forma clara y profesional
                por qué un cliente podría abandonar
                el servicio.
                """
            },

            {
                "role": "user",

                "content": prompt
            }
        ],

        temperature=0.4
    )

    return response.choices[0].message.content