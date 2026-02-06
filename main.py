import os
import time
from typing import TypedDict, Annotated, List, Literal
from dotenv import load_dotenv

# LangChain y Gemini
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

# LangGraph
from langgraph.graph import StateGraph, END

load_dotenv(override=True)

# 1. Configuración de la Base de Conocimiento (RAG)
def initialize_vector_store(folder_path="./manuales"):
    """
    Carga PDFs, los fragmenta y crea una base de datos vectorial en memoria.
    """
    print(f"--- Cargando documentos desde {folder_path} ---")
    
    # Cargar PDFs de la carpeta
    loader = PyPDFDirectoryLoader(folder_path)
    docs = loader.load()
    
    if docs:
        print(f"--- Documentos cargados ({len(docs)} páginas): ---")
        for doc in docs[:3]:  # Mostrar solo los primeros para no saturar consola
            print(f"  - {doc.metadata.get('source', 'Desconocido')}")
        if len(docs) > 3:
            print(f"  ... y {len(docs)-3} más.")
    else:
        print("--- No se encontraron documentos PDF en la carpeta especificada. ---")
    
    # Dividir el texto en trozos pequeños para que Gemini los procese mejor
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    # Crear embeddings (vectores) usando Gemini
    embeddings = GoogleGenerativeAIEmbeddings(model=os.getenv("EMBEDDING_MODEL"))
    
    # Crear la base de datos vectorial procesando por lotes para evitar Rate Limits
    vectorstore = None
    batch_size = 10  # Tamaño del lote
    
    total_splits = len(splits)
    print(f"--- Procesando {total_splits} fragmentos de texto... ---")
    
    for i in range(0, total_splits, batch_size):
        batch = splits[i:i + batch_size]
        print(f"Procesando lote {i//batch_size + 1}/{(total_splits + batch_size - 1)//batch_size}...")
        
        if vectorstore is None:
            vectorstore = Chroma.from_documents(documents=batch, embedding=embeddings)
        else:
            vectorstore.add_documents(batch)
        
        # Pausa para respetar el límite de la API (adjusta si es necesario)
        if i + batch_size < total_splits:
            time.sleep(5)
            
    return vectorstore.as_retriever(search_kwargs={"k": 3})

# Inicializamos el retriever globalmente para este ejemplo
retriever = initialize_vector_store(os.getenv("DOCUMENTOS_SOPORTE"))

# 2. Definición del Estado
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], "Historial"]
    context: str  # Aquí guardaremos lo extraído de los PDFs

# 3. Nodos del Grafo

def router(state: AgentState) -> Literal["retrieve", "direct_response"]:
    """
    Decide si la última pregunta requiere consulta técnica.
    """
    last_message = state["messages"][-1].content.lower()
    # Si la pregunta es corta o un saludo, respondemos directo
    if len(last_message.split()) < 4:
        return "direct_response"
    return "retrieve"

def retrieve_from_pdfs(state: AgentState):
    """
    Busca información relevante en los documentos PDF cargados.
    """
    query = state["messages"][-1].content
    print(f"--- Consultando base de conocimiento para: '{query}' ---")
    
    # Buscamos en los documentos
    docs = retriever.invoke(query)
    # Unimos los fragmentos encontrados en un solo string
    content = "\n\n".join([doc.page_content for doc in docs])
    
    return {"context": content}

def call_model(state: AgentState):
    """
    Genera la respuesta usando Gemini y el contexto de los PDFs.
    """
    messages = state["messages"]
    contexto = state.get("context", "No se encontró información relevante en los manuales.")
    
    system_message = SystemMessage(content=(
        "Eres un asistente técnico experto. \n"
        # "Utiliza EXCLUSIVAMENTE la siguiente información de los manuales para responder. "
        "Utiliza la información del contexto disponible para responder. sino consulta en la web.\n"
        "las respuestas deben ser concisas y directas.\n"
        "Si la información no es suficiente, indícalo claramente.\n\n"
        f"CONTEXTO DE LOS MANUALES:\n{contexto}"
    ))
    
    llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL"))
    response = llm.invoke([system_message] + messages)
    return {"messages": [response]}

# 4. Construcción del Grafo
workflow = StateGraph(AgentState)

workflow.add_node("retriever", retrieve_from_pdfs)
workflow.add_node("agent", call_model)

workflow.set_conditional_entry_point(
    router,
    {
        "retrieve": "retriever",
        "direct_response": "agent"
    }
)

workflow.add_edge("retriever", "agent")
workflow.add_edge("agent", END)

app = workflow.compile()

# 5. Ejecución
if __name__ == "__main__":
    print("--- Agente de Soporte PDF con LangGraph ---")
    # Asegúrate de que la carpeta './documentos_soporte' exista con tus PDFs
    # Asegúrate de que la carpeta definida en DOCUMENTOS_SOPORTE exista
    docs_path = os.getenv("DOCUMENTOS_SOPORTE")
    if not os.path.exists(docs_path):
        os.makedirs(docs_path)
        print(f"Aviso: Carpeta '{docs_path}' creada. Añade tus PDFs ahí.")
    
    history = []
    while True:
        user_input = input("\nUsuario: ")
        if user_input.lower() in ["salir", "exit"]: break
        
        history.append(HumanMessage(content=user_input))
        output = app.invoke({"messages": history, "context": ""})
        
        ai_msg = output["messages"][-1]
        print(f"\nIA: {ai_msg.content}")
        history.append(ai_msg)