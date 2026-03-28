"""
RAG Chatbot Core Module
Handles all RAG chain initialization and document processing
"""

from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_community.llms import Ollama
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ================= SEPARATORS =================
MARKDOWN_SEPARATORS = [
    "\n#{1,6} ",
    "```\n",
    "\n\\*\\*\\*+\n",
    "\n---+\n",
    "\n___+\n",
    "\n\n",
    "\n",
    " ",
    ""
]

# ================= PROMPT TEMPLATE =================
PROMPT_TEMPLATE = (
    "You are a strict, citation-focused assistant.\n"
    "RULES:\n"
    "1) Only use context\n"
    "2) If not found → say 'I don't know'\n"
    "3) Cite like (source:page)\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)

# ================= FORMAT DOCS =================
def format_docs(docs):
    """Format retrieved documents with metadata"""
    formatted = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "N/A")
        content = doc.page_content
        formatted.append(f"{content}\n(source:{source}, page:{page})")
    return "\n\n".join(formatted)

# ================= INITIALIZE RAG CHAIN =================
def initialize_rag_chain(papers_path: str = "./papers", db_path: str = "./db"):
    """
    Initialize and return the RAG chain
    
    Args:
        papers_path: Path to folder containing PDF documents
        db_path: Path to vector database directory
        
    Returns:
        RAG chain object ready to invoke
    """
    
    # Load documents
    loader = DirectoryLoader(
        path=papers_path,
        glob="**/*.pdf",
        loader_cls=UnstructuredFileLoader,
        show_progress=True,
        use_multithreading=True
    )
    
    docs = loader.load()
    
    if not docs:
        raise ValueError(f"No PDF documents found in {papers_path}")
    
    # Split documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        add_start_index=True,
        strip_whitespace=True,
        separators=MARKDOWN_SEPARATORS
    )
    
    splits = text_splitter.split_documents(docs)
    
    # Create embeddings
    embedding = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    # Create vector store
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embedding,
        persist_directory=db_path
    )
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    # Initialize LLM
    llm = Ollama(model="llama3")
    
    # Create prompt
    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )
    
    # Build RAG chain
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain

# ================= CLI INTERFACE =================
if __name__ == "__main__":
    rag_chain = initialize_rag_chain()
    
    while True:
        query = input("Bạn hỏi: ")
        if query == "exit":
            break

        answer = rag_chain.invoke(query)
        print("\n ChatBot:\n", answer)
        print("\n" + "="*50)