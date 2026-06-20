# Classic_Rag

A classic retrieval-augmented generation demo for financial documents. The app uses Voyage AI embeddings, Pinecone for vector search, and Gemini for answer generation.

## Files

- `app.py` - Streamlit dashboard
- `chat.py` - terminal chat client for an existing Pinecone index
- `ingest.py` - PDF ingestion and vectorization script
- `config.py` - shared `.env` loading and environment validation

## Setup

1. Create a virtual environment and install dependencies:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Create a `.env` file next to the scripts:

   ```env
   VOYAGE_API_KEY=your_voyage_api_key_here
   PINECONE_API_KEY=your_pinecone_api_key_here
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

3. Run ingestion first:

   ```bash
   python ingest.py
   ```

4. Start the chat client:

   ```bash
   python chat.py
   ```

5. Or launch the Streamlit app:

   ```bash
   streamlit run app.py
   ```

## Notes

- Do not commit `.env` or any API keys.
- `temp_report.pdf` is ignored and should be treated as a local working file only.
- If you need to share configuration, copy `.env.example` instead of the real `.env` file.
