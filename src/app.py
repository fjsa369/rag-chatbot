import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import gradio as gr

load_dotenv()

INDEX_PATH = "index_faiss"

print("Cargando índice...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
db = FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
retriever = db.as_retriever(search_kwargs={"k": 4})

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.3,
)

prompt = PromptTemplate.from_template("""
Usa el siguiente contexto para responder la pregunta en español.
Si no encuentras la respuesta en el contexto, di que no lo sabes.

Contexto:
{context}

Pregunta: {question}
Respuesta:""")

def formatear_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

cadena = (
    {"context": retriever | formatear_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

def responder(pregunta, historial):
    return cadena.invoke(pregunta)

demo = gr.ChatInterface(
    fn=responder,
    title="RAG Chatbot — Deep Learning (Ian Goodfellow)",
    description="Hazle preguntas al libro de Deep Learning de Ian Goodfellow.",
    examples=[
        "¿Qué es backpropagation?",
        "¿Qué es una función de activación?",
        "¿Cómo funciona una CNN?",
    ],
)

if __name__ == "__main__":
    demo.launch()
