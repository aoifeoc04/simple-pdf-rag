# %% Simple RAG over PDFs with Ollama
import os
from pathlib import Path
from langchain_ollama import ChatOllama
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# %% Paths
DATA_DIR = "data"
INDEX_DIR = "faiss_index"

# %% Load the PDFs
def load_pdfs():
    pdfs = list(Path(DATA_DIR).rglob("*.pdf"))
    if not pdfs:
        raise RuntimeError(f"No PDFs found in {DATA_DIR}/")
    print(f"Found {len(pdfs)} PDFs:")
    for p in pdfs:
        print(" -", p.name)
    docs = []
    for p in pdfs:
        loader = PyPDFLoader(str(p))
        docs.extend(loader.load())
    return docs

# %% Build or load FAISS index
def build_or_load_index():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    if Path(INDEX_DIR).exists():
        vectordb = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
        print("Loaded existing FAISS index.")
        return vectordb
    print("Creating new FAISS index...")
    docs = load_pdfs()
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    vectordb = FAISS.from_documents(chunks, embeddings)
    Path(INDEX_DIR).mkdir(parents=True, exist_ok=True)
    vectordb.save_local(INDEX_DIR)
    print("Index built and saved.")
    return vectordb

# %% Build RAG chain
def make_chain(retriever):
    llm = ChatOllama(
        model="gemma2:2b",
        base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        temperature=0.2,
        num_predict=256,
    )
    prompt = ChatPromptTemplate.from_template(
        "You are a helpful assistant. Use ONLY the context below to answer.\n"
        "If unsure, say you don't know.\n\n"
        "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )

    def fmt(docs):
        return "\n\n".join(
            f"[{i+1}] {d.metadata.get('source','(unknown)')} p.{d.metadata.get('page','?')}:\n{d.page_content}"
            for i, d in enumerate(docs)
        )

    chain = (
        {"context": retriever | fmt, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain

# %% Ask a question
def ask(q: str):
    vectordb = build_or_load_index()
    retriever = vectordb.as_retriever(search_kwargs={"k": 4})
    chain = make_chain(retriever)
    answer = chain.invoke(q)
    sources = retriever.get_relevant_documents(q)
    cites = [f"{s.metadata.get('source','?')} p.{s.metadata.get('page','?')}" for s in sources]
    return answer, list(dict.fromkeys(cites))

# %% Run an example question
if __name__ == "__main__":
    question = "What are the main topics discussed across both papers?"
    answer, sources = ask(question)
    print("\nQ:", question)
    print("\nAnswer:\n", answer)
    print("\nSources:")
    for s in sources:
        print(" -", s)
