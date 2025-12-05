import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# 1. Cargar variables de entorno
load_dotenv()

# 2. Configurar el LLM para usar OpenRouter
# Nota: Usamos ChatOpenAI pero cambiamos la base_url a la de OpenRouter
llm = ChatOpenAI(
    model="google/gemini-2.0-flash-exp:free", # Puedes cambiar esto por cualquier modelo de OpenRouter
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0.7 # Creatividad (0 = preciso, 1 = creativo)
)

# 3. Definir los mensajes
# SystemMessage: Le da el rol o comportamiento al modelo.
# HumanMessage: Es lo que tú (o el usuario) le pregunta.
mensajes = [
    SystemMessage(content="Eres un asistente experto en tecnología y muy conciso."),
    HumanMessage(content="¿Qué es LangChain en una sola frase?")
]

# 4. Invocar al modelo
print("Pensando...")
respuesta = llm.invoke(mensajes)

# 5. Mostrar el resultado
print("\n--- Respuesta del Modelo ---")
print(respuesta.content)