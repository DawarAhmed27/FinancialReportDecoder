import streamlit as st
import time
import os
from google import genai
from google.genai.errors import APIError
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_voyageai import VoyageAIEmbeddings
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from config import load_classic_rag_env, require_env

load_classic_rag_env()

VOYAGE_API_KEY = require_env("VOYAGE_API_KEY")
PINECONE_API_KEY = require_env("PINECONE_API_KEY")
GEMINI_API_KEY = require_env("GEMINI_API_KEY")

# ==========================================
# 2. UI SETTINGS & CSS THEME
# ==========================================
st.set_page_config(page_title="Fin-Decoder", page_icon="🌿", layout="wide")

if os.path.exists("logo.png"):
    st.logo("logo.png")

st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Sora:wght@600;700&display=swap');
        html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif !important; }
        h1, h2, h3, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 { font-family: 'Sora', sans-serif !important; font-weight: 700 !important; }
        :root {
            --sage-50:  #f4f8f3; --sage-100: #e6f0e3; --sage-200: #cfe3ca;
            --sage-300: #aed2a6; --sage-400: #87bb7c; --sage-500: #5ea058;
            --sage-600: #3f8240; --sage-700: #2f6631; --powder:   #fbfdfa; --ink: #2b3a2c;
        }
        .stApp { background: linear-gradient(160deg, var(--powder) 0%, var(--sage-50) 45%, #eef6ea 100%); color: var(--ink); }
        section[data-testid="stSidebar"] { background: linear-gradient(180deg, #ffffff 0%, var(--sage-50) 100%); border-right: 1px solid var(--sage-200); }
        h1 { background: linear-gradient(90deg, var(--sage-700), var(--sage-400)); -webkit-background-clip: text; -webkit-text-fill-color: transparent; animation: fadeUp 0.6s ease-out forwards; }
        @keyframes fadeUp { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: translateY(0); } }
        .stChatMessage { animation: fadeUp 0.45s ease-out forwards; }
        div[data-testid="stChatMessageContent"] { background: #ffffff; border: 1px solid var(--sage-200); border-radius: 16px; padding: 12px 16px; box-shadow: 0 2px 10px rgba(63, 130, 64, 0.06); }
        .stButton>button { background: linear-gradient(135deg, var(--sage-400), var(--sage-600)); color: white; border: none; border-radius: 10px; font-weight: 600; transition: all 0.25s ease; box-shadow: 0 2px 8px rgba(63, 130, 64, 0.18); }
        .stButton>button:hover { transform: translateY(-3px); box-shadow: 0 8px 20px rgba(63, 130, 64, 0.28); color: white; }
        [data-testid="stFileUploader"] { background: var(--sage-50); border: 1.5px dashed var(--sage-300); border-radius: 14px; padding: 14px; }
        .summary-card { background: linear-gradient(135deg, #ffffff 0%, var(--sage-50) 100%); border: 1px solid var(--sage-200); border-left: 5px solid var(--sage-500); border-radius: 16px; padding: 20px 22px; box-shadow: 0 4px 18px rgba(63, 130, 64, 0.08); animation: fadeUp 0.6s ease-out forwards; font-size: 1.02rem; line-height: 1.55; }
        .status-pill { display: inline-flex; align-items: center; gap: 8px; background: var(--sage-100); color: var(--sage-700); border: 1px solid var(--sage-300); padding: 8px 14px; border-radius: 999px; font-weight: 600; font-size: 0.9rem; }
        .status-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--sage-500); }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 3. INITIALIZE BACKEND SYSTEMS
# ==========================================
if "backend_ready" not in st.session_state:
    st.session_state.client = genai.Client(api_key=GEMINI_API_KEY)
    st.session_state.embeddings = VoyageAIEmbeddings(model="voyage-finance-2")
    st.session_state.pc = Pinecone(api_key=PINECONE_API_KEY)
    st.session_state.index_name = "financial-rag"
    
    # Ensure index exists
    if st.session_state.index_name not in st.session_state.pc.list_indexes().names():
        st.session_state.pc.create_index(name=st.session_state.index_name, dimension=1024, metric="cosine", spec=ServerlessSpec(cloud="aws", region="us-east-1"))
    
    st.session_state.vector_store = PineconeVectorStore(index_name=st.session_state.index_name, embedding=st.session_state.embeddings)
    st.session_state.backend_ready = True

if "doc_processed" not in st.session_state:
    st.session_state.doc_processed = False
if "summary" not in st.session_state:
    st.session_state.summary = ""
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Hello! I am your AI financial analyst. Connect to your database or upload a new report to begin."}]

# ==========================================
# 4. RAG GENERATION ENGINE (The Brains)
# ==========================================
def get_rag_response(user_query):
    # 1. Search Pinecone
    docs = st.session_state.vector_store.similarity_search(user_query, k=3)
    retrieved_context = "\n\n---\n\n".join([doc.page_content for doc in docs])
    
    # 2. Build Prompt
    final_prompt = f"""
    You are an expert Wall Street financial analyst. Use ONLY the context provided below to answer the user's question. 
    If the answer is not contained in the context, say "I cannot find the answer in the document."
    Keep your answers highly professional, structured, and easy to read.
    
    Context from Document:
    {retrieved_context}
    
    User Question: {user_query}
    """
    
    # 3. Generate Answer
    response = st.session_state.client.models.generate_content(
        model="gemini-2.5-flash", 
        contents=final_prompt
    )
    return response.text

# ==========================================
# 5. THE SIDEBAR (File Management)
# ==========================================
with st.sidebar:
    st.markdown("### 🌿 Document Management")

    if not st.session_state.doc_processed:
        # Shortcut for testing!
        if st.button("⚡ Connect to Existing Database", use_container_width=True):
            with st.spinner("Connecting to Pinecone..."):
                st.session_state.summary = get_rag_response("Provide a brief, 3-sentence executive summary of the company's financials based on the documents.")
                st.session_state.doc_processed = True
                st.rerun()
                
        st.markdown("<hr style='margin: 10px 0;'>", unsafe_allow_html=True)
        st.caption("OR Upload a New Document")
        
        uploaded_pdf = st.file_uploader("Upload 10-K (PDF)", type=["pdf"])

        if uploaded_pdf is not None:
            with st.status("Vectorizing Document Pipeline...", expanded=True) as status:
                try:
                    # Save local
                    st.write("📥 Loading PDF...")
                    temp_path = "temp_report.pdf"
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_pdf.getbuffer())
                    
                    # Chunking
                    st.write("✂️ Splitting into semantic chunks...")
                    loader = PyPDFLoader(temp_path)
                    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(loader.load())
                    
                    # Upload to Pinecone
                    st.write("☁️ Uploading to Pinecone Cloud...")
                    batch_size = 10
                    progress_bar = st.progress(0)
                    total_chunks = len(chunks)
                    
                    for i in range(0, total_chunks, batch_size):
                        batch = chunks[i:i + batch_size]
                        st.session_state.vector_store.add_documents(batch)
                        
                        # Update UI
                        progress = min(1.0, (i + batch_size) / total_chunks)
                        progress_bar.progress(progress)
                        
                        if i + batch_size < total_chunks:
                            st.write(f"⏳ Pausing 25s for Voyage AI rate limits... ({int(progress*100)}%)")
                            time.sleep(25)

                    st.session_state.summary = get_rag_response("Provide a brief, 3-sentence executive summary of the company's financials based on the documents.")
                    st.session_state.doc_processed = True
                    os.remove(temp_path)
                    status.update(label="✅ Document Vectorized & Ready!", state="complete", expanded=False)
                    time.sleep(1)
                    st.rerun()

                except Exception as e:
                    status.update(label="❌ Error processing document", state="error")
                    st.error(str(e))

    else:
        st.markdown('<div class="status-pill"><span class="status-dot"></span>Vector DB Connected</div>', unsafe_allow_html=True)
        st.write("")
        if st.button("🔄 Reset Environment"):
            st.session_state.doc_processed = False
            st.session_state.summary = ""
            st.session_state.messages = [{"role": "assistant", "content": "Hello! I am your AI financial analyst. Connect to your database or upload a new report to begin."}]
            st.rerun()

# ==========================================
# 6. THE MAIN DASHBOARD
# ==========================================
st.title("📈 Financial Report Decoder")
st.caption("Enterprise RAG architecture powered by Voyage AI & Pinecone Vector DB")

if st.session_state.doc_processed:
    # Executive Summary
    st.subheader("📊 Executive Summary")
    st.markdown(f'<div class="summary-card">{st.session_state.summary}</div>', unsafe_allow_html=True)
    st.write("")
    st.divider()

    # Quick Actions
    st.subheader("⚡ Quick Actions")
    col1, col2, col3 = st.columns(3)

    def trigger_quick_action(prompt_text):
        st.session_state.messages.append({"role": "user", "content": prompt_text})
        with st.spinner("Querying Vector Database..."):
            answer = get_rag_response(prompt_text)
            st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()

    if col1.button("📉 Total Revenue", use_container_width=True):
        trigger_quick_action("What is the total revenue or total profit mentioned in this report? Be highly specific.")

    if col2.button("⚠️ List Risk Factors", use_container_width=True):
        trigger_quick_action("Summarize the top risk factors or potential liabilities mentioned in this document.")

    if col3.button("🔮 Future Outlook", use_container_width=True):
        trigger_quick_action("What is the company's future outlook or forward-looking guidance?")

    st.divider()

# ==========================================
# 7. THE CHAT INTERFACE
# ==========================================
for message in st.session_state.messages:
    avatar = "🌿" if message["role"] == "assistant" else "🧑‍💼"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

if user_input := st.chat_input("E.g., What was the total profit for 2025?"):
    if not st.session_state.doc_processed:
        st.warning("Please connect to the database or upload a document first!")
    else:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user", avatar="🧑‍💼"):
            st.markdown(user_input)

        with st.chat_message("assistant", avatar="🌿"):
            try:
                with st.spinner("Searching Vector Database..."):
                    answer = get_rag_response(user_input)
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except APIError as e:
                st.error(f"⚠️ **Gemini Server Busy:** {e.message}. Please try again in 30 seconds.")
            except Exception as e:
                st.error(f"⚠️ **Unexpected Error:** {e}")