import os
import gradio as gr
import json
from dotenv import load_dotenv

# Importaciones básicas (Las seguras)
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Monitorización
from langfuse.langchain import CallbackHandler

load_dotenv()
handler = CallbackHandler()

# --- 1. CONFIGURACIÓN LLM ---
# Usamos Llama 3.3. Si te da error 429, cambia a "meta-llama/llama-3.1-8b-instruct:free"
llm = ChatOpenAI(
    model="meta-llama/llama-3.3-70b-instruct:free", 
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0,
    streaming=False # Desactivamos streaming para evitar errores extra
)

# --- 2. RAG (MANUAL DE EMPLEADO) ---
print("--- Cargando Manual... ---")
try:
    loader = TextLoader("Manual_de_empleado.txt", encoding="utf-8")
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
    retriever = vectorstore.as_retriever()
except Exception as e:
    print(f"Advertencia: {e}")
    retriever = None

# --- 3. DEFINICIÓN DE HERRAMIENTAS (FUNCIONES PYTHON) ---

def herramienta_calcular_bonus(args):
    """Calcula bonus. Espera dict: {'sueldo': int, 'nota': int}"""
    try:
        sueldo = int(args.get("sueldo", 0))
        nota = int(args.get("nota", 0))
        try:
            match nota:
                case 0|1|2|3 :
                    return "0 euros, desempeño bajo"
                case 4:
                    return f"{sueldo*0.10} euros"
                case 5:
                    return f"{sueldo*0.15} euros"
        except:
            return f"Ha ocurrido un error {Exception}"


    except:
        return "Error en los datos numéricos."

def herramienta_consultar_manual(args):
    """Consulta RAG. Espera dict: {'consulta': str}"""
    try:
        query = args.get("consulta", "")
        if not retriever: return "Manual no disponible."
        # Mini cadena RAG manual
        docs = retriever.invoke(query)
        contexto = "\n".join([d.page_content for d in docs])
        
        # Pedimos al LLM que resuma la respuesta del manual
        prompt_rag = f"Basándote en este texto: '{contexto}', responde a: '{query}'"
        respuesta = llm.invoke(prompt_rag)
        return respuesta.content
    except Exception as e:
        return f"Error leyendo manual: {str(e)}"

# --- 4. CEREBRO DEL AGENTE (REACT MANUAL) ---

def agente_orquestador(input_usuario):
    """
    Este es el 'Agente' manual.
    1. Le damos instrucciones para que pida herramientas en formato JSON.
    2. Si detectamos JSON, ejecutamos la herramienta en Python.
    3. Devolvemos el resultado.
    """
    
    # A. PROMPT DE SISTEMA (Ingeniería de Prompt para simular un Agente)
    system_prompt = """Eres un Asistente de RRHH experto.
    Tienes acceso a dos herramientas ocultas.
    
    REGLAS DE PENSAMIENTO:
    1. Si el usuario pregunta por dinero, bonus o salario:
       DEBES RESPONDER SOLO CON ESTE FORMATO JSON EXACTO:
       ```json
       {"accion": "calcular_bonus", "datos": {"sueldo": 20000, "nota": 5}}
       ```
    
    2. Si el usuario pregunta por normas, vacaciones, ropa, el manual, los horarios, los beneficios o si necesita soporte IT:
       DEBES RESPONDER SOLO CON ESTE FORMATO JSON EXACTO:
       ```json
       {"accion": "consultar_manual", "datos": {"consulta": "resumen de la pregunta"}}
       ```
    
    3. Si es un saludo o conversación normal, responde normalmente en texto plano.
    
    IMPORTANTE: No expliques lo que vas a hacer, solo dame el JSON o la respuesta.
    """
    
    mensajes = [
        ("system", system_prompt),
        ("human", input_usuario)
    ]
    
    # B. PRIMERA LLAMADA AL LLM
    # (Usamos handler para que Langfuse grabe esto)
    print("--- Agente Pensando... ---")
    respuesta_raw = llm.invoke(mensajes, config={"callbacks": [handler]})
    texto_respuesta = respuesta_raw.content.strip()
    
    # C. DETECCIÓN Y EJECUCIÓN DE HERRAMIENTAS
    # Buscamos si el modelo nos ha devuelto un bloque de código JSON
    if "json" in texto_respuesta.lower() or "{" in texto_respuesta:
        try:
            # Limpiamos el texto para quedarnos solo con el JSON
            inicio = texto_respuesta.find("{")
            fin = texto_respuesta.rfind("}") + 1
            json_str = texto_respuesta[inicio:fin]
            
            datos_orden = json.loads(json_str)
            accion = datos_orden.get("accion")
            argumentos = datos_orden.get("datos")
            
            resultado_herramienta = ""
            
            if accion == "calcular_bonus":
                print(f"--- Ejecutando Herramienta: Calculadora ({argumentos}) ---")
                resultado_herramienta = herramienta_calcular_bonus(argumentos)
                
            elif accion == "consultar_manual":
                print(f"--- Ejecutando Herramienta: Manual ({argumentos}) ---")
                resultado_herramienta = herramienta_consultar_manual(argumentos)
            
            # D. RESPUESTA FINAL
            # Le damos el dato técnico al LLM para que lo ponga bonito al usuario
            mensaje_final = f"He ejecutado la herramienta interna '{accion}'. El resultado técnico es: {resultado_herramienta}. Por favor, responde al usuario amablemente con este dato."
            
            mensajes.append(("ai", texto_respuesta)) # Historial de lo que pensó
            mensajes.append(("system", mensaje_final)) # Resultado de la herramienta
            
            respuesta_final = llm.invoke(mensajes, config={"callbacks": [handler]})
            return respuesta_final.content
            
        except Exception as e:
            # Si falla el JSON, devolvemos lo que dijo el modelo tal cual
            return f"Intenté usar una herramienta pero fallé: {e}. Respuesta original: {texto_respuesta}"

    # Si no hubo JSON, devolvemos la respuesta normal
    return texto_respuesta

# --- 5. INTERFAZ GRADIO ---
def procesar(texto):
    try:
        return agente_orquestador(texto)
    except Exception as e:
        return f"Error crítico: {e}"

interfaz = gr.Interface(
    fn=procesar,
    inputs="text",
    outputs="text",
    title="Asistente RRHH (Modo ReAct Textual)",
    description="Agente robusto que funciona con modelos gratuitos.",
    examples=[
        ["Calcula mi bonus: gano 30000 y saqué un 5"], 
        ["¿Qué ropa puedo llevar?"],
        ["Hola, buenos días"]
    ]
)

if __name__ == "__main__":
    interfaz.launch()