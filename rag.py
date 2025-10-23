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
DATA_DIR = "data" # folder containing PDFs
INDEX_DIR = "faiss_index" # where the FAISS index is saved or loaded

# %% Load the PDFs
def load_pdfs():
    """
    Recursively find all PDFs under DATA_DIR and load them as LangChain Documents.

    Returns all pages from all PDFs as Document objects 
    Raises a runtime error if no PDFs are found

    """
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
    """
    Load an existing FAISS index if present or else build it from PDFs

    Returns a FAISS vector store with embeddings for all chunks

    """
    # Turn text into numerical vectors that capture meaning (semantic embedding)
    # These embedding will later be used for 'dense retrieval' which is finding similar text by meaning, not exact words
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    if Path(INDEX_DIR).exists():
        # This allows FAISS to safely reload data saved by Python earlier (it's safe because I created the index myself)
        vectordb = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
        print("Loaded existing FAISS index.")
        return vectordb
    
    # Build a new index from the documents
    print("Creating new FAISS index...")
    docs = load_pdfs()

    # Chunk to manageable sizes for embedding - with retrieval overlap
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
    chunks = splitter.split_documents(docs)

    # Create a searchable FAISS DB from the text chunks using their embeddings
    vectordb = FAISS.from_documents(chunks, embeddings)

    # Save the index locally so it can be loaded next time
    Path(INDEX_DIR).mkdir(parents=True, exist_ok=True)
    vectordb.save_local(INDEX_DIR)
    print("Index built and saved.")
    return vectordb

# %% Build RAG chain
def make_chain(retriever):
    """
    Create a simple RAG chain: retrieve context -> prompt -> LLM -> string output

    Returns a chain that takes a question (str) and returns an answer (str)

    """
    # Local LLM served by Ollama
    llm = ChatOllama(
        model="gemma2:2b",
        base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        temperature=0.2,
        num_predict=256,
    )

    # Creates a prompt template to constrain answers to retrieved context
    prompt = ChatPromptTemplate.from_template(
        "You are a helpful assistant. Use ONLY the context below to answer.\n"
        "If unsure, say you don't know.\n\n"
        "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    
    # Print retrieved docs into a single context string
    def fmt(docs):
        return "\n\n".join(
            f"[{i+1}] {d.metadata.get('source','(unknown)')} p.{d.metadata.get('page','?')}:\n{d.page_content}"
            for i, d in enumerate(docs)
        )
    
    # Build {context, question} -> prompt -> LLM -> str
    chain = (
        {"context": retriever | fmt, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain

# %% Ask a question
def ask(q: str):
    """
    Ask a question about the PDFs and get an answer with sources

    Steps:
    1. Make sure the FAISS index exists (load or build it if missing)
    2. Find the most relevant text chunks to the question (top=k matches)
    3. Send the chunks + the question to the LLM
    4. Return the model's answer and the source PDF pages it used

    Input: The user's question in plain language 
    Returns: The model's answer (as text), a list of citation strings e.g. 'filename.pdf p.3'
    """
    # Load/ create the FAISS vector store
    vectordb = build_or_load_index()

    # Turn the FAISS store into a retriever - retriever will return the top 4 most relevant chunks for a question
    retriever = vectordb.as_retriever(search_kwargs={"k": 4})

    # Build a full RAG chain (retrieve context, formate context and question into a prompt, send prompt to the LLM)
    chain = make_chain(retriever)

    # Run the user's question to get an answer
    answer = chain.invoke(q)

    # Get the documents that were used as context
    sources = retriever.get_relevant_documents(q)

    # Format each source as 'filename.pdf p.X'
    cites = [f"{s.metadata.get('source','?')} p.{s.metadata.get('page','?')}" for s in sources]

    # Return the model's answer and its supporting sources
    return answer, list(dict.fromkeys(cites))

# %% Run an example question
if __name__ == "__main__":
    # Example query
    question = "What is an owls anatomy"
    answer, sources = ask(question)
    print("\nQ:", question)
    print("\nAnswer:\n", answer)
    print("\nSources:")
    for s in sources:
        print(" -", s)

