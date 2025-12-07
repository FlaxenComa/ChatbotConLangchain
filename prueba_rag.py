import os
from dotenv import load_dotenv

# Importaciones básicas que SÍ te funcionarán
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langfuse.langchain import CallbackHandler

# 1. Configuración de Monitorización (LangSmith)
# Para cumplir el punto de la actividad: "Monitoriza el uso..."
# Solo necesitas estas variables. Regístrate en smith.langchain.com para la API Key.
'''
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Proyecto_Asistente_Empresarial"
os.environ["LANGCHAIN_API_KEY"] =  os.getenv("LANGCHAIN_API_KEY")# Pon tu key real o usa .env
'''

load_dotenv()

handler = CallbackHandler()

# 2. Configurar LLM
llm = ChatOpenAI(
    model="meta-llama/llama-3.3-70b-instruct:free", # <--- CAMBIA ESTO
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0
)

# 3. Cargar y Vectorizar
loader = TextLoader("Manual_de_empleado.txt", encoding="utf-8")
docs = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
retriever = vectorstore.as_retriever()

# 4. Definir la lógica del RAG manualmente (LCEL)

# Función auxiliar para juntar los trozos de texto recuperados
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

template = """Eres un asistente. Usa el siguiente contexto para responder:
{context}

Pregunta: {question}
"""
prompt = ChatPromptTemplate.from_template(template)

# Flujo paso a paso:
# 1. RunnablePassthrough: Deja pasar la pregunta tal cual.
# 2. retriever | format_docs: Busca documentos y los convierte a texto.
# 3. prompt: Junta todo.
# 4. llm: Responde.
# 5. StrOutputParser: Limpia la respuesta para que sea solo texto.

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 5. Ejecutar
print("--- Preguntando con monitorización en Langfuse ---")
respuesta = rag_chain.invoke(
    "¿Qué pasa si tengo una urgencia informática?",
    config={"callbacks": [handler]}
)
print(respuesta)