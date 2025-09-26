import pdfplumber
from openai import OpenAI
from dotenv import load_dotenv
import os
import uuid
from langchain_openai import OpenAIEmbeddings
try:
    from langchain_chroma import Chroma as LCChroma
except Exception:
    from langchain_community.vectorstores import Chroma as LCChroma

# Load environment variables from .env file
load_dotenv()

# --- 1. CLIENT INITIALIZATION ---
# Setup for OpenAI and ChromaDB clients using environment variables.

# Initialize OpenAI client
# Note: "gpt-5-mini" is not a recognized OpenAI model. 
# I am using "gpt-4o-mini" as a valid, high-performance alternative.
# Please replace "gpt-4o-mini" with the actual model you intend to use.
try:
    openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    embedding_model = "text-embedding-3-large"
    llm_model = os.getenv("OPENAI_CHAT_MODEL", "gpt-5-mini")
except Exception as e:
    print(f"Error initializing OpenAI client: {e}")
    # Handle error appropriately, maybe exit or raise
    raise

# Initialize LangChain Embeddings and Chroma Vector Store (persistent)
try:
    embeddings = OpenAIEmbeddings(
        model=embedding_model,
        api_key=os.getenv("OPENAI_API_KEY")
    )

    vectorstore = LCChroma(
        collection_name=os.getenv("COLLECTION_NAME", "rag_docs"),
        persist_directory=os.getenv("CHROMA_DB_PATH", "./chroma_db"),
        embedding_function=embeddings
    )
except Exception as e:
    print(f"Error initializing LangChain Chroma vector store: {e}")
    raise

# Retrieval configuration
RETRIEVAL_SEARCH_TYPE = os.getenv("RETRIEVAL_SEARCH_TYPE", "mmr")  # "similarity" or "mmr"
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "10"))
RETRIEVAL_FETCH_K = int(os.getenv("RETRIEVAL_FETCH_K", "30"))
RETRIEVAL_MMR_LAMBDA = float(os.getenv("RETRIEVAL_MMR_LAMBDA", "0.7"))


# --- 2. TEXT AND TABLE PROCESSING LOGIC ---

def chunk_text(text: str) -> list[str]:
    """
    Splits text into chunks based on paragraphs.
    This approach maintains semantic cohesion better than fixed-size chunking.
    """
    # Split by double newlines to identify paragraphs, and remove any empty strings
    paragraphs = text.split('\n\n')
    return [p.strip() for p in paragraphs if p.strip()]

def has_tables(pdf_path: str) -> bool:
    """Check if the PDF contains any tables (retained from original)."""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            if page.extract_tables():
                return True
    return False

def process_pdf(file_path: str, return_sentences: bool = False):
    """
    Processes a PDF file by extracting text and tables, then storing them in a vector database.
    
    IMPROVEMENT: This function now handles data with more precision:
    1.  **Text vs. Tables**: It processes plain text and tables separately.
    2.  **Structure Preservation**: Tables are converted to Markdown strings, preserving their
        row-column structure. This is crucial for accurate querying.
    3.  **Better Chunking**: Text is chunked by paragraphs to keep related sentences together.
    4.  **Metadata**: Each chunk and table is stored with metadata (page, type) for context.
    """
    documents_to_add = []
    metadatas_to_add = []
    
    with pdfplumber.open(file_path) as pdf:
        for page_idx, page in enumerate(pdf.pages, start=1):
            # A. Extract and process plain text from the page
            page_text = page.extract_text()
            if page_text:
                text_chunks = chunk_text(page_text)
                for chunk in text_chunks:
                    documents_to_add.append(chunk)
                    metadatas_to_add.append({
                        "source_file": os.path.basename(file_path),
                        "page": page_idx,
                        "type": "text"
                    })

            # B. Extract tables and store them as complete Markdown strings
            page_tables = page.extract_tables()
            for table in page_tables:
                if not table or not table[0]:  # Skip empty or invalid tables
                    continue
                
                # Convert table data to a structured Markdown string
                headers = [str(h).strip() for h in table[0]]
                markdown_table = "| " + " | ".join(headers) + " |\n"
                markdown_table += "| " + "--- |" * len(headers) + "\n"
                for row in table[1:]:
                    # Ensure row has same number of columns as headers for consistency
                    if len(row) == len(headers):
                        processed_row = [str(cell).strip() if cell is not None else "" for cell in row]
                        markdown_table += "| " + " | ".join(processed_row) + " |\n"
                
                documents_to_add.append(markdown_table)
                metadatas_to_add.append({
                    "source_file": os.path.basename(file_path),
                    "page": page_idx,
                    "type": "table"
                })

    # C. Add all collected documents and metadata to the vector store
    if documents_to_add:
        ids = [str(uuid.uuid4()) for _ in documents_to_add]
        vectorstore.add_texts(
            texts=documents_to_add,
            metadatas=metadatas_to_add,
            ids=ids
        )
        # Persistence is automatic when using a persist_directory with LangChain Chroma
    
    # The 'return_sentences' logic is kept for API compatibility, but it is now
    # disconnected from the indexing process. It generates sentences on-the-fly if requested.
    if return_sentences:
        table_sentences_log = []
        with pdfplumber.open(file_path) as pdf:
            for page_idx, page in enumerate(pdf.pages, start=1):
                tables = page.extract_tables()
                for tbl_idx, table in enumerate(tables, start=1):
                    table_sentences = convert_table_to_sentences(table)
                    table_sentences_log.append({
                        "page": page_idx,
                        "table_index": tbl_idx,
                        "sentences": table_sentences,
                    })
        return table_sentences_log
        
    return None


# --- 3. RAG QUERYING AND LLM INTERACTION ---

def query_rag(question: str) -> str:
    """
    Query the RAG pipeline. This function is UNCHANGED as requested.
    Its accuracy is improved by the high-quality, structured context retrieved
    from the vector database, which now includes full Markdown tables.
    """
    # Retrieve relevant documents using a LangChain retriever
    if RETRIEVAL_SEARCH_TYPE == "mmr":
        retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": RETRIEVAL_K,
                "fetch_k": RETRIEVAL_FETCH_K,
                "lambda_mult": RETRIEVAL_MMR_LAMBDA,
            },
        )
    else:
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": RETRIEVAL_K},
        )

    docs = retriever.get_relevant_documents(question)
    context_str = "\n\n".join([d.page_content for d in docs])
    
    # The original prompt that will now receive better context
    prompt = f"""
    Based on the following context, answer the question accurately and concisely.
    
    Context:
    {context_str}
    
    Question: {question}
    """
    
    # Generate the answer using the LLM
    response = openai_client.chat.completions.create(
        model=llm_model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant that answers based on provided context."},
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content

def convert_table_to_sentences(table: list[list[str]]) -> str:
    """
    This function is UNCHANGED as requested.
    It uses an LLM to convert a table into descriptive sentences.
    It is called by the `/upload_pdf` endpoint if `include_sentences=True`.
    """
    if not table or not table[0]:
        return ""
    headers = [str(h) for h in table[0]]
    rows = table[1:]
    markdown_table = "| " + " | ".join(headers) + " |\n"
    markdown_table += "| " + "---|" * len(headers) + "\n"
    for row in rows:
        # Filter out rows that don't match the header count to avoid errors
        if len(row) == len(headers):
            markdown_table += "| " + " | ".join(map(str, row)) + " |\n"
    
    prompt = f"""
    You are an expert data-to-text converter.  
    Your task is to transform the following markdown table into clear, natural, and detailed narrative sentences.  

    Guidelines:
    - For each row, describe it fully by including every column that has a value.  
    - Mention the column header explicitly, followed by its value, in a smooth and natural way.  
    - If a cell is empty, skip it silently (never mention blanks, None, or missing data).  
    - Each row should result in one or more fluent sentences that together give a complete, human-readable description.  
    - Avoid bullet points, lists, or structured formatting. Write in plain flowing prose only.  
    - Make the sentences engaging and easy to read, while still preserving accuracy.  
    - Maintain consistency in style across all rows.  
    - Do not add extra commentary beyond what is in the table.  

    Now, convert the following markdown table into descriptive sentences:  

    {markdown_table}
    """
    
    response = openai_client.chat.completions.create(
        model=llm_model,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content