# Agente de Soporte con IA, RAG y LangGraph

Este proyecto implementa un agente de inteligencia artificial diseñado para responder consultas técnicas basándose en una base de conocimientos extraída de archivos PDF (manuales, documentación, etc.). Utiliza **LangGraph** para orquestar el flujo de la conversación, **LangChain** para el manejo de documentos y embeddings, y **Google Gemini** como motor de LLM y embeddings.

## 🚀 ¿En qué consiste el proyecto?

El objetivo principal es proporcionar respuestas precisas y contextualizadas a partir de documentos locales, evitando alucinaciones y centrando la generación de texto en la información provista.

El sistema funciona mediante **RAG (Retrieval-Augmented Generation)**:
1.  **Ingesta de Documentos:** Al iniciar, el sistema lee todos los archivos PDF ubicados en la carpeta configurada (por defecto `./manuales`).
2.  **Procesamiento:** Divide el texto en fragmentos manejables y genera "embeddings" (representaciones vectoriales) de cada fragmento utilizando modelos de Google.
3.  **Almacenamiento:** Guarda estos vectores en una base de datos vectorial local (ChromaDB) para realizar búsquedas semánticas rápidas.
4.  **Interacción:** Cuando el usuario hace una pregunta, el agente decide si necesita consultar la base de conocimientos o si puede responder directamente.

## 🧠 Lógica de los Grafos (LangGraph)

El flujo de trabajo del agente está modelado como un grafo de estados (`StateGraph`), lo que permite una toma de decisiones más robusta y flexible que una cadena lineal simple.

### Estructura del Grafo

El grafo se compone de los siguientes elementos:

1.  **Estado (`AgentState`)**:
    *   Mantiene el historial de la conversación (`messages`).
    *   Almacena el contexto recuperado de los documentos (`context`).

2.  **Nodos (Pasos del proceso)**:
    *   **`router` (Router Lógico)**: Es el punto de entrada condicional. Analiza la pregunta del usuario.
        *   Si la pregunta es simple o corta (menos de 4 palabras), decide ir directamente a generar una respuesta (`direct_response`).
        *   Si la pregunta es más compleja, decide ir al paso de recuperación de información (`retrieve`).
    *   **`retriever` (Recuperador)**: Busca en la base de datos vectorial los fragmentos de texto más relevantes relacionados con la pregunta del usuario y los añade al `context` del estado.
        *   *Conexión*: Después de recuperar la información, pasa siempre al nodo `agent`.
    *   **`agent` (Generador)**: Invoca al modelo LLM (Gemini).
        *   Si hay contexto recuperado, lo utiliza para responder la pregunta basándose *exclusivamente* en esa información.
        *   Si no hubo recuperación (respuesta directa), responde usando su conocimiento general (útil para saludos o preguntas triviales).

3.  **Flujo Visual**:
    *   `Inicio` -> `Router`
    *   `Router` -> ¿Pregunta Corta? -> `Agent` -> `Fin`
    *   `Router` -> ¿Pregunta Compleja? -> `Retriever` -> `Agent` -> `Fin`

## 🛠️ Instrucciones de Instalación

Sigue estos pasos para poner en marcha el proyecto en tu máquina local.

### Prerrequisitos
*   Python 3.10 o superior (recomendado).
*   Una API Key de Google AI (Gemini).

### Pasos

1.  **Clonar el repositorio** (o descargar los archivos):
    Asegúrate de tener los archivos `main.py`, `requirements.txt` y `.env` (o crearlo) en una carpeta.

2.  **Crear y activar un entorno virtual (Opcional pero recomendado)**:
    ```bash
    python -m venv .venv
    # En macOS/Linux:
    source .venv/bin/activate
    # En Windows:
    .venv\Scripts\activate
    ```

3.  **Instalar dependencias**:
    Ejecuta el siguiente comando para instalar todas las librerías necesarias:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Configurar variables de entorno**:
    Crea un archivo llamado `.env` en la raíz del proyecto y añade tus claves y configuraciones. Ejemplo de contenido para `.env`:
    ```env
    GOOGLE_API_KEY=tu_api_key_aqui
    GEMINI_MODEL=gemini-1.5-flash
    EMBEDDING_MODEL=models/embedding-001
    DOCUMENTOS_SOPORTE=./manuales
    ```
    *Asegúrate de reemplazar `tu_api_key_aqui` con una clave válida obtenida en [Google AI Studio](https://aistudio.google.com/).*

5.  **Añadir documentos PDF**:
    Crea una carpeta llamada `manuales` (o el nombre que hayas puesto en `DOCUMENTOS_SOPORTE`) en la raíz del proyecto y coloca ahí los archivos PDF que servirán como base de conocimiento.

6.  **Ejecutar el agente**:
    Inicia la aplicación con:
    ```bash
    python main.py
    ```

¡Listo! Ahora puedes interactuar con el agente desde la terminal. Escribe tu pregunta y presiona Enter. Escribe "salir" o "exit" para terminar la sesión.
