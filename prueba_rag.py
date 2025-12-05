import os
from dotenv import load_dotenv

# Importaciones específicas para tus versiones instaladas
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma  # Esta es la librería que te daba error antes
from langchain. import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# 1. Cargar API Key
load_dotenv()

# 2. Configurar el LLM (Gemini vía OpenRouter)
llm = ChatOpenAI(
    model="google/gemini-2.0-flash-exp:free",
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0
)

# 3. Cargar y procesar el documento
print("--- Procesando Documento ---")
loader = TextLoader("manual_empleado.txt", encoding="utf-8")
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)

# 4. Crear Base de Datos Vectorial (Chroma)
# Usamos HuggingFace localmente para no gastar créditos
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
retriever = vectorstore.as_retriever()

# 5. Crear la cadena RAG
system_prompt = (
    "Eres un asistente de RRHH útil y amable. "
    "Usa el siguiente contexto para responder la pregunta. "
    "Si no está en el contexto, di que no lo sabes."
    "\n\n"
    "{context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# 6. Prueba
print("--- Preguntando al RAG ---")
response = rag_chain.invoke({"input": "¿Cuál es la política de teletrabajo?"})
print(response["answer"])