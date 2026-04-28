from dotenv import load_dotenv
import os
load_dotenv()

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
from langchain_groq import ChatGroq
from langchain_community.vectorstores import InMemoryVectorStore
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
import streamlit as st


# ================= SESSION =================
if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False

if "agent" not in st.session_state:
    st.session_state.agent = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# ================= PROCESS =================
def process_document(path):
    loader = PyPDFDirectoryLoader(path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    docs = splitter.split_documents(docs)

  

    vector_db = InMemoryVectorStore.from_documents(
        documents=docs,
        embedding=embeddings
    )

    groq_api_key = os.environ["GROQ_API_KEY"]

    llm = ChatGroq(
        groq_api_key=groq_api_key,
       model="llama-3.1-8b-instant"
    )

    @tool
    def retrieve_context(query: str):
        """Retrieve documents relevant to a query."""
        context = ""
        docs_found = vector_db.similarity_search(query=query, k=3)

        for doc in docs_found:
            context += doc.page_content + "\n\n"

        return context

    system_prompt = """You are a helpful assistant.
Use retrieved context to answer questions.
Always use retrieve_context tool when needed."""

    memory = InMemorySaver()

    agent = create_agent(
        model=llm,
        tools=[retrieve_context],
        system_prompt=system_prompt,
        checkpointer=memory
    )

    st.session_state.agent = agent
    st.session_state.document_uploaded = True


# ================= UI =================
st.title("📄 RAG PDF Chatbot")

if not st.session_state.document_uploaded:
    uploaded = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded:
        with st.spinner("Processing..."):
            path = "./doc_files/"
            os.makedirs(path, exist_ok=True)

            for file in uploaded:
                with open(path + file.name, "wb") as f:
                    f.write(file.getvalue())

            process_document(path)
            st.rerun()


# ================= CHAT =================
if st.session_state.document_uploaded and st.session_state.agent:

    for message in st.session_state.messages:
        st.chat_message(message["role"]).markdown(message["content"])

    query = st.chat_input("Ask anything about your PDF...")

    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        st.chat_message("user").markdown(query)

        response = st.session_state.agent.invoke(
            {"messages": [{"role": "user", "content": query}]},
            {"configurable": {"thread_id": 1}}
        )

        answer = response["messages"][-1].content

        st.chat_message("ai").markdown(answer)
        st.session_state.messages.append({"role": "ai", "content": answer})