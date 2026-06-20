import os
from langchain_voyageai import VoyageAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from google import genai
from config import load_classic_rag_env, require_env

load_classic_rag_env()

index_name = "financial-rag"

VOYAGE_API_KEY = require_env("VOYAGE_API_KEY")
PINECONE_API_KEY = require_env("PINECONE_API_KEY")
GEMINI_API_KEY = require_env("GEMINI_API_KEY")

print("🔌 Connecting to Voyage AI & Pinecone...")
# 2. Initialize the exact same embedding model used for ingestion
embeddings = VoyageAIEmbeddings(
    voyage_api_key=VOYAGE_API_KEY,
    model="voyage-finance-2"
)

# 3. Connect to your existing Pinecone Index
vector_store = PineconeVectorStore(index_name=index_name, embedding=embeddings)

# 4. Initialize Google Gemini (The Generator)
client = genai.Client(api_key=GEMINI_API_KEY)

print("✅ Systems Online! You are now chatting with your Vector Database.\n")
print("Type 'quit' to exit.\n")

# 5. The Chat Loop
while True:
    user_query = input("🧑‍💼 You: ")
    
    if user_query.lower() in ['quit', 'exit']:
        break
    if not user_query.strip():
        continue

    # --- THE MAGIC OF RAG HAPPENS HERE ---
    
    # Step A: Search Pinecone for the top 3 most relevant chunks
    docs = vector_store.similarity_search(user_query, k=3)
    
    # Step B: Stitch those chunks together into one block of text
    retrieved_context = "\n\n---\n\n".join([doc.page_content for doc in docs])
    
    # Step C: Build the prompt for Gemini
    final_prompt = f"""
    You are an expert financial analyst. Use ONLY the context provided below to answer the user's question. 
    If the answer is not contained in the context, say "I cannot find the answer in the document."
    
    Context from 10-K Document:
    {retrieved_context}
    
    User Question: {user_query}
    """
    
    # Step D: Generate the answer
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash", 
            contents=final_prompt
        )
        print(f"\n🌿 Gemini: {response.text}\n")
        
        # Optional: Print the sources so you can see exactly what Pinecone retrieved!
        # print(f"🔍 [Retrieved from chunks: {len(docs)}]") 
        
    except Exception as e:
        print(f"\n⚠️ Error: {e}\n")