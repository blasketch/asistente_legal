import os

from dotenv import load_dotenv

# Importamos la base de datos vectorial
from langchain_chroma import Chroma

# Importamos el cargador de PDFs
from langchain_community.document_loaders import PyPDFLoader

# Importamos los modelos de OpenAI
from langchain_openai import OpenAIEmbeddings

# Importamos el divisor de texto
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Cargar variables de entorno (API Key)
load_dotenv()

# Rutas (esto ayuda a que funcione en cualquier ordenador)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "../../data")
DB_PATH = os.path.join(BASE_DIR, "../../chroma_db")


def ingest_file(filename: str):
    """
    Procesa un PDF, lo divide y guarda sus vectores en ChromaDB.
    """
    file_path = os.path.join(DATA_PATH, filename)
    print(f"📄 Cargando archivo: {file_path}...")

    # 1. Cargar el PDF
    loader = PyPDFLoader(file_path)
    raw_docs = loader.load()
    print(f"   -> PDF cargado con {len(raw_docs)} páginas.")

    # 2. Dividir el texto (Splitting)
    # Usamos un chunk_size de 1000 caracteres con un solapamiento (overlap) de 200.
    # El overlap es CRUCIAL en documentos legales para no cortar frases a la mitad y perder contexto
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, add_start_index=True
    )
    chunks = text_splitter.split_documents(raw_docs)
    print(f"   -> Texto dividido en {len(chunks)} fragmentos (chunks).")

    # 3. Guardar en Base de Datos Vectorial (Vector Store)
    print("🧠 Generando embeddings y guardando en ChromaDB...")

    # OpenAIEmbeddings transforma texto en vectores de 1536 dimensiones
    Chroma.from_documents(
        documents=chunks,
        embedding=OpenAIEmbeddings(),
        persist_directory=DB_PATH,  # Aquí se guardan los datos físicamente
    )

    print("✅ Ingestión completada. Los datos están listos para ser consultados.")


if __name__ == "__main__":
    # Cambia 'contrato_prueba.pdf' por el nombre REAL de tu archivo en /data
    ingest_file("contrato_indefinido.pdf")
