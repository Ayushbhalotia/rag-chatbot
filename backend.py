from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import FakeEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import InMemoryVectorStore

app = FastAPI()

# CORS (IMPORTANT)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

vector_db = None
chat_history = []

llm = ChatGroq(
    groq_api_key=os.environ["GROQ_API_KEY"],
    model="llama-3.1-8b-instant"
)

class Query(BaseModel):
    question: str


# ================= UPLOAD =================
@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    path = "./doc_files/"
    os.makedirs(path, exist_ok=True)

    file_path = os.path.join(path, file.filename)

    with open(file_path, "wb") as f:
        f.write(await file.read())

    return {"message": f"✅ {file.filename} uploaded successfully"}


# ================= LOAD =================
@app.post("/load")
def load_docs():
    global vector_db, chat_history

    path = "./doc_files/"

    if not os.path.exists(path) or len(os.listdir(path)) == 0:
        return {"error": "❌ No PDF found. Upload first!"}

    loader = PyPDFDirectoryLoader(path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    docs = splitter.split_documents(docs)

    embeddings = FakeEmbeddings(size=384)
    vector_db = InMemoryVectorStore.from_documents(docs, embeddings)

    chat_history = []

    return {"message": f"✅ Loaded {len(docs)} chunks"}


# ================= ASK =================
@app.post("/ask")
def ask(q: Query):
    global vector_db, chat_history

    if vector_db is None:
        return {"answer": "⚠️ Load documents first"}

    docs = vector_db.similarity_search(q.question, k=3)
    context = "\n".join([d.page_content for d in docs])

    history_text = "\n".join(chat_history)

    prompt = f"""
    Conversation:
    {history_text}

    Context:
    {context}

    Question:
    {q.question}
    """

    response = llm.invoke(prompt)
    answer = response.content

    chat_history.append(f"User: {q.question}")
    chat_history.append(f"AI: {answer}")

    return {"answer": answer}