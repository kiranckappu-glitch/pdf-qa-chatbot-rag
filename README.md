# PDF Q&A Chatbot (RAG)

An AI chatbot that answers questions from your PDF documents using Retrieval-Augmented Generation (RAG). Upload one or more PDFs, ask a question, and get an answer grounded in the documents, with page-level sources.

## Features
- Upload one or more PDFs and ask questions about them
- Answers cite the source file and page number
- Runs a local embedding model, so no embedding API cost
- **Search-only mode:** works without an API key and shows the most relevant passages
- Simple web interface built with Streamlit

## How it works
1. Extract text from each PDF page
2. Split the text into overlapping chunks (800 characters, 150 overlap)
3. Convert every chunk into a vector (embedding) with a local model
4. For a question, find the 4 most similar chunks using cosine similarity
5. Send those chunks and the question to Claude, which writes the answer using only the provided excerpts

If the answer is not in the documents, the chatbot says so instead of guessing.

## Tech stack
- **Language:** Python
- **Interface:** Streamlit
- **PDF parsing:** pypdf
- **Embeddings:** sentence-transformers (`all-MiniLM-L6-v2`)
- **Similarity search:** NumPy (cosine similarity)
- **LLM:** Claude via the Anthropic API

## Run it locally
1. Clone the repository
   ```
   git clone https://github.com/kiranckappu-glitch/pdf-qa-chatbot-rag.git
   cd pdf-qa-chatbot-rag
   ```
2. Install the requirements
   ```
   pip install -r requirements.txt
   ```
3. (Optional) Add your Anthropic API key. Copy `.env.example` to `.env` and set:
   ```
   ANTHROPIC_API_KEY=your_key_here
   ```
   You can also paste the key into the app's sidebar. Without a key the app runs in search-only mode.
4. Start the app
   ```
   streamlit run app.py
   ```

## Settings
You can change these values at the top of `app.py`:
- `CHUNK_SIZE` and `CHUNK_OVERLAP`: how the text is split
- `TOP_K`: how many passages are sent to the model
- `CLAUDE_MODEL`: the Claude model to use (can also be set with an environment variable)

## Future improvements
- Support for scanned PDFs with OCR
- A persistent vector database for large document collections
- Conversation memory for follow-up questions

## License
MIT
