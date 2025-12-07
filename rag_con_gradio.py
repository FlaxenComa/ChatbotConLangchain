import os
import gradio as gr  # <--- IMPORTACIÓN NUEVA
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 1. Monitorizacion
from langfuse.langchain import CallbackHandler

load_dotenv()

# Inicializamos el "espía" de Langfuse
handler = CallbackHandler()

# 2. Definimos el modelo
# Nota: Si este modelo falla por sobrecarga (429), recuerda cambiar a un modelo "free" de OpenRouter
llm = ChatOpenAI(
    model="meta-llama/llama-3.3-70b-instruct:free",
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0
)

# 3. Carga de datos
# Asegúrate de que "Manual_de_empleado.txt" existe en la misma carpeta
print("--- Cargando Manual y Creando Vectores (Solo una vez) ---")
loader = TextLoader("Manual_de_empleado.txt", encoding="utf-8")
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Guardamos en vectorstore
vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
retriever = vectorstore.as_retriever()

# 4. Cadena RAG (LCEL)
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

template = """Eres un asistente de RRHH útil y profesional. 
Usa el siguiente contexto para responder a la pregunta del empleado.
Si la respuesta no está en el contexto, di amablemente que no tienes esa información.

Contexto:
{context}

Pregunta: {question}
"""
prompt = ChatPromptTemplate.from_template(template)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 5. Definimos la función que usará Gradio
# Esta función recibe texto y devuelve texto
def consultar_asistente(pregunta):
    print(f"Pregunta recibida: {pregunta}")
    try:
        respuesta = rag_chain.invoke(
            pregunta,
            config={"callbacks": [handler]}  # Monitorización activa
        )
        return respuesta
    except Exception as e:
        return f"Ocurrió un error al consultar el modelo: {str(e)}"

# 6. Crear la Interfaz
# 
interfaz = gr.Interface(
    fn=consultar_asistente,          # La función que acabamos de crear
    inputs=gr.Textbox(lines=2, placeholder="Escribe tu duda aquí (ej: vacaciones, teletrabajo...)"), 
    outputs="text",
    title="🤖 Asistente Virtual de RRHH",
    description="Pregúntame cualquier duda sobre el Manual de Empleado (Políticas, vacaciones, vestimenta, etc).",
    examples=[                       # Botones de ejemplo para probar rápido
        ["¿Cuántos días de teletrabajo tengo?"],
        ["¿Puedo ir en pantalones cortos a la oficina?"],
        ["¿Qué hago si se rompe mi portátil?"]
    ]
)

# 7. Lanzar la aplicación
if __name__ == "__main__":
    print("Lanzando interfaz web...")
    interfaz.launch()