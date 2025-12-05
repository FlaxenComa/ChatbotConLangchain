import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# --- 1. Definir la Herramienta (Tool) ---
# El decorador @tool convierte una función normal de Python en algo que el LLM puede usar.
# La descripción (docstring) es CRUCIAL: le dice al LLM cuándo usarla.

@tool
def calcular_bonus_anual(sueldo_base: int, nivel_performance: int) -> str:
    """
    Calcula el bonus anual de un empleado basado en su sueldo y desempeño.
    Usa esta herramienta cuando te pregunten cuánto bonus le toca a alguien.
    
    Args:
        sueldo_base: El salario anual del empleado (ej. 30000).
        nivel_performance: Un número del 1 al 5 (5 es excelente).
    """
    # Lógica interna que el LLM no sabe hacer, pero Python sí
    if nivel_performance < 3:
        return "0€ (El desempeño es bajo, no corresponde bonus)."
    
    porcentaje = 0.05  # 5% base
    if nivel_performance == 4:
        porcentaje = 0.10
    elif nivel_performance == 5:
        porcentaje = 0.15
        
    bonus = sueldo_base * porcentaje
    return f"{bonus}€"

# Lista de herramientas disponibles para el agente
tools = [calcular_bonus_anual]

# --- 2. Configurar el LLM con Herramientas ---
llm = ChatOpenAI(
    model="google/gemini-2.0-flash-exp:free",
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0
)

# --- 3. Crear el Prompt del Agente ---
# "placeholder" es donde LangChain inyectará el historial de lo que ha hecho el agente
prompt = ChatPromptTemplate.from_messages([
    ("system", "Eres un asistente financiero útil."),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"), 
])

# --- 4. Construir el Agente ---
agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# --- 5. Probarlo ---
print("--- Prueba 1: Pregunta normal (sin herramienta) ---")
res1 = agent_executor.invoke({"input": "Hola, ¿cómo estás?"})
print(f"Agente: {res1['output']}\n")

print("--- Prueba 2: Pregunta que requiere cálculo (Agente decide usar herramienta) ---")
# Fíjate que le hablo en lenguaje natural, él extraerá los números solo.
res2 = agent_executor.invoke({"input": "Soy Juan, gano 40000 euros y mi jefe me puso un 5 en la evaluación. ¿Cuánto me toca de bonus?"})
print(f"Agente: {res2['output']}")