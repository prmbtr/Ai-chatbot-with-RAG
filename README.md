# Ai-chatbot-with-RAG
Imports and Setup

Imported libraries: flask, langchain, langgraph, faiss, huggingface embeddings, rapidfuzz, etc.

Configured Gemini API Key from conf.py.

LLM Initialization

Set up Gemini-1.5-flash model using ChatGoogleGenerativeAI.

This acts as the response generator.

Document Loader (PDF)

Loaded a sample PDF file using PyPDFLoader.

Split text into chunks (1000 tokens with 200 overlap) using RecursiveCharacterTextSplitter.

This allows retrieval at a granular level.

Vector Store (FAISS + Embeddings)

Used HuggingFaceEmbeddings (MiniLM-L6-v2) to embed the text chunks.

Stored embeddings in FAISS vector store for fast similarity search.

Created a FAISS retriever (k=3) to fetch top 3 relevant chunks per query.

Web Retriever (DuckDuckGo)

Implemented a custom retriever class using DuckDuckGoSearchRun.

Returns search results wrapped as LangChain Document.

Added asynchronous support (_aget_relevant_documents).

Hybrid Retriever (Ensemble)

Combined FAISS retriever (PDF knowledge base) and DuckDuckGo retriever (web search).

Used EnsembleRetriever with weights [0.5, 0.5].

This balances local document knowledge with live web knowledge.

Prompting

Pulled a RAG-specific prompt from langchain hub.

Ensures structured input to Gemini (question + context + history).

Application State (TypedDict)

Defined State with:

question: user input

context: retrieved documents

answer: generated response

history: list of past Q/A for memory

Pipeline Functions

retrieve() → gets documents from hybrid retriever.

generate() → combines context + history, passes into Gemini, saves updated history.

StateGraph Workflow

Built a pipeline graph using StateGraph.

Sequence: START → retrieve → generate.

Compiled into an executable chatbot flow.

Memory Functions

Implemented save_memory() and load_memory() to persist conversation history in chat_memory.json.

Memory ensures context awareness across turns.

Small Talk Detection (Improved)

Used rapidfuzz for fuzzy matching against a list of greetings/small talk phrases.

Supports:

Exact matches

Substring matches

Fuzzy similarity ≥ 80%

Example: “heyyya” → detected as “hey”.

Flask Web App

/ route handles GET (load page) and POST (process user input).

Logic:

If user types “exit/quit” → chatbot stops.

If input is small talk → Gemini replies directly (no retrieval).

Otherwise → query goes through RAG pipeline.

Renders responses in ragfile.html.

Run Application

Flask app runs in debug mode (app.run(debug=True)).

Accessible at http://127.0.0.1:5000/.
