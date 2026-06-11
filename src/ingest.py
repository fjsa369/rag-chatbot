import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

PDF_PATH = "data/"

def cargar_documentos():
    docs = []
    for archivo in os.listdir(PDF_PATH):
        if archivo.endswith(".pdf"):
            print(f"Cargando: {archivo}")
            loader = PyPDFLoader(PDF_PATH + archivo)
            docs.extend(loader.load())
    print(f"Total de páginas cargadas: {len(docs)}")
    return docs

def dividir_chunks(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = splitter.split_documents(docs)
    print(f"Total de chunks generados: {len(chunks)}")
    return chunks

if __name__ == "__main__":
    docs = cargar_documentos()
    chunks = dividir_chunks(docs)
    print(f"\nEjemplo de chunk:")
    print(chunks[0].page_content)
