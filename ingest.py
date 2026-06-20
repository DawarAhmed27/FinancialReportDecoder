import os
import time
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_voyageai import VoyageAIEmbeddings
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from config import load_classic_rag_env, require_env

load_classic_rag_env()

VOYAGE_API_KEY = require_env("VOYAGE_API_KEY")
PINECONE_API_KEY = require_env("PINECONE_API_KEY")

# 2. Initialize Pinecone
pc = Pinecone(api_key=PINECONE_API_KEY)
index_name = "financial-rag"

# Create the index programmatically if it doesn't exist
if index_name not in pc.list_indexes().names():
    print("Creating Pinecone index (1024 dimensions for Voyage AI)...")
    pc.create_index(
        name=index_name,
        dimension=1024, 
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

# 3. Load the PDF
print("Loading PDF...")
loader = PyPDFLoader("temp_report.pdf") 
documents = loader.load()

# 4. Chunk the text
print("Splitting text into chunks...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, 
    chunk_overlap=200 
)
chunks = text_splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks.")

# 5. Initialize Voyage AI's Financial Embedding Model
print("Connecting to Voyage AI...")
embeddings = VoyageAIEmbeddings(
    voyage_api_key=VOYAGE_API_KEY,
    model="voyage-finance-2"
)

# 6. Initialize Pinecone Vector Store
print("Connecting to Pinecone Vector Store...")
vector_store = PineconeVectorStore(index_name=index_name, embedding=embeddings)

# 7. Upload to Pinecone in strictly controlled batches
print("Starting batched upload to respect Voyage AI free tier limits...")
batch_size = 10  # Reduced to strictly stay under 10k tokens per minute
total_chunks = len(chunks)

for i in range(0, total_chunks, batch_size):
    batch = chunks[i:i + batch_size]
    current_batch_num = (i // batch_size) + 1
    total_batches = (total_chunks // batch_size) + 1
    
    print(f"Uploading batch {current_batch_num}/{total_batches} ({len(batch)} chunks)...")
    
    # Upload this specific small batch
    vector_store.add_documents(batch)
    
    # If there are more batches left, pause to reset the tokens-per-minute window
    if i + batch_size < total_chunks:
        print("⏳ Pausing for 25 seconds to strictly avoid Rate Limits...")
        time.sleep(25)

print("✅ Success! Ingestion complete. Your entire document is fully vectorized in your Pinecone Cloud database.")

