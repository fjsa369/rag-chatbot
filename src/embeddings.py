import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

PDF_PATH = "data/"
INDEX_PATH = "index_faiss"

def cargar_y_dividir():
    docs = []
    for archivo in os.listdir(PDF_PATH):
        if archivo.endswith(".pdf"):
            print(f"Cargando: {archivo}")
            loader = PyPDFLoader(PDF_PATH + archivo)
            docs.extend(loader.load())
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    print(f"Chunks listos: {len(chunks)}")
    return chunks

def generar_index(chunks):
    print("Generando embeddings... (puede tardar 3-5 minutos)")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(INDEX_PATH)
    print(f"Índice guardado en: {INDEX_PATH}/")

if __name__ == "__main__":
    chunks = cargar_y_dividir()
    generar_index(chunks)
    print("Listo.")
