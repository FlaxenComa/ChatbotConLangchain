# Documentación del Proyecto: Asistente Empresarial Inteligente

## 1. Uso del Procesamiento del Lenguaje Natural (NLP)

Este proyecto no se limita a un chatbot convencional de preguntas y respuestas predefinidas. Utiliza técnicas avanzadas de Procesamiento del Lenguaje Natural (NLP) para dotar al sistema de capacidad de razonamiento y toma de decisiones autónoma.

El sistema aplica el NLP en tres niveles fundamentales para mejorar la experiencia del usuario y la eficiencia operativa:

### 1. Comprensión de Intención (Intent Recognition)
El modelo analiza la semántica de la frase del usuario para clasificar su intención real. A diferencia de los sistemas basados en palabras clave, este asistente diferencia el contexto:
* Si el usuario saluda o charla ("Hola", "¿Qué tal?"), el sistema responde de forma conversacional.
* Si el usuario plantea una duda normativa ("¿Cuántos días de vacaciones tengo?"), el sistema activa el motor de búsqueda RAG.
* Si el usuario solicita un cálculo ("Calcula mi variable"), el sistema activa el motor matemático.

**Utilidad:** Esto permite unificar múltiples herramientas empresariales en una sola interfaz conversacional fluida, eliminando la necesidad de que el empleado navegue por menús complejos.

### 2. Extracción de Entidades y Datos (Entity Extraction)
A través de técnicas de *prompting* avanzado, el modelo es capaz de procesar texto desestructurado (lenguaje natural) y extraer datos estructurados precisos.
* *Ejemplo:* De la frase "gano 20 mil euros y mi nota de evaluación fue un 5", el modelo identifica y extrae los parámetros `sueldo=20000` y `nota=5` para estructurarlos en un formato JSON ejecutable por el código.

**Utilidad:** Elimina la necesidad de formularios rígidos. El usuario puede aportar los datos hablando naturalmente, reduciendo la fricción y el tiempo de gestión.

### 3. Búsqueda Semántica (RAG - Retrieval Augmented Generation)
Se utilizan **Embeddings** para transformar tanto el manual de empleado como las preguntas del usuario en vectores matemáticos de alta dimensión. Esto permite al sistema encontrar respuestas basadas en la similitud semántica (significado) y no solo en la coincidencia exacta de caracteres.
* *Ejemplo:* Si el usuario pregunta por "vestimenta", el sistema entiende que los apartados sobre "ropa", "uniforme" o "apariencia" son relevantes.

**Utilidad:** Permite al empleado encontrar información corporativa usando su propio vocabulario, sin necesidad de conocer la terminología técnica exacta del manual.

---

## 2. Diagrama Conversacional

El flujo lógico del Agente sigue una arquitectura **ReAct (Reasoning + Acting)** adaptada. El "Cerebro" (LLM) actúa como un orquestador central que recibe el input del usuario y decide dinámicamente si debe responder directamente o solicitar la ejecución de una herramienta específica mediante una salida estructurada.

![*\[Imagen del diagrama generado\]*
](Diagrama.png)
---

## 3. Detalles Técnicos

A continuación se detalla la arquitectura técnica utilizada para la implementación del prototipo:

### Modelo de Lenguaje (LLM)
* **Modelo:** `meta-llama/llama-3.3-70b-instruct` (accedido vía OpenRouter).
* **Justificación:** Se ha seleccionado este modelo por su excelente capacidad de razonamiento lógico y seguimiento de instrucciones complejas, lo cual es crítico para que el agente genere correctamente las estructuras JSON de control sin errores de sintaxis.
* **Configuración:** Se ha establecido una **Temperatura de 0.0**. Esto minimiza la creatividad ("alucinaciones") y asegura que las respuestas sean deterministas, algo obligatorio cuando se tratan datos financieros o normativas de empresa.

### Arquitectura RAG (Retrieval Augmented Generation)
* **Base de Datos Vectorial:** **ChromaDB**. Se utiliza como almacén vectorial local para indexar los fragmentos del manual.
* **Modelo de Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (de HuggingFace). Este modelo transforma el texto en vectores de 384 dimensiones. Es ligero y eficiente para capturar similitudes semánticas en español.
* **Chunking (Fragmentación):** Se utiliza `RecursiveCharacterTextSplitter` con un tamaño de bloque de 1000 caracteres y una superposición (*overlap*) de 200 caracteres para mantener el contexto entre párrafos adyacentes.

### Diseño del Agente (Patrón ReAct Manual)
Para garantizar la compatibilidad con diversos proveedores de modelos y evitar limitaciones de API, se implementó una arquitectura de agente manual basada en texto:
1.  **System Prompt:** Se instruye al modelo para actuar como un orquestador que debe emitir bloques de código JSON específicos (`{"accion": "...", "datos": "..."}`) cuando detecta la necesidad de usar una herramienta.
2.  **Parser de Python:** El código backend intercepta estas salidas JSON, ejecuta la función local correspondiente (Python nativo para cálculos o Cadena RAG para consultas) y devuelve el resultado al modelo.
3.  **Síntesis:** El modelo recibe el resultado técnico de la herramienta y lo traduce a una respuesta amable para el usuario final.

### Monitorización y Despliegue
* **Langfuse:** Herramienta de observabilidad integrada mediante *Callbacks*. Permite auditar en tiempo real las trazas de ejecución, inspeccionando qué herramienta eligió el agente, qué contexto recuperó el RAG y los tiempos de latencia.
* **Gradio:** Biblioteca utilizada para construir la interfaz web del chatbot, permitiendo una interacción visual accesible y demostrativa.