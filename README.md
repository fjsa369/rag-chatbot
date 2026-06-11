# RAG Chatbot — Deep Learning Q&A

Chatbot que responde preguntas sobre el libro Deep Learning de Ian Goodfellow usando RAG.

## Stack
- LangChain — orquestación del pipeline RAG
- sentence-transformers — embeddings locales all-MiniLM-L6-v2
- FAISS — vector store local
- Groq + Llama 3.3 70B — generación de respuestas
- Gradio — interfaz web

## Instalación

git clone https://github.com/fjsa369/rag-chatbot.git
cd rag-chatbot
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

Crea un archivo .env con tu GROQ_API_KEY

## Uso

1. Añade tus PDFs en data/
2. Genera el índice: python src/embeddings.py
3. Lanza la app: python src/app.py

## Autor
fjsa369
