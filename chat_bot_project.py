
"""Chatbot with smalltalk enabled"""
from rapidfuzz import fuzz
import os
import json
import bs4
from flask import Flask, request, render_template
from langchain import hub
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph
from langgraph.constants import START
from typing_extensions import List, TypedDict

# Vector store + embeddings + Gemini LLM
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.documents import Document
from langchain.retrievers import EnsembleRetriever
from langchain_core.retrievers import BaseRetriever
from conf import gemini_key

# -----------------------------------
# Set up Gemini
# -----------------------------------
os.environ["GOOGLE_API_KEY"] = gemini_key
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")

# -----------------------------------
# Load documents (PDF)
# -----------------------------------
loader = PyPDFLoader(r"C:\Users\HP\Desktop\Natural Language Processing\datasets\computer_vision_essay.pdf")
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
all_splits = text_splitter.split_documents(docs)

# -----------------------------------
# Initialize FAISS vector store
# -----------------------------------
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = FAISS.from_documents(all_splits, embeddings)

# Create FAISS retriever
faiss_retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# -----------------------------------
# Add Web Retriever (DuckDuckGo)
# -----------------------------------
search_tool = DuckDuckGoSearchRun()

class DuckDuckGoRetriever(BaseRetriever):
    def _get_relevant_documents(self, query: str, run_manager=None) -> List[Document]:
        result = search_tool.run(query)
        return [Document(page_content=result, metadata={"source": "web"})]

    async def _aget_relevant_documents(self, query: str, run_manager=None) -> List[Document]:
        return self._get_relevant_documents(query, run_manager)

# Instantiate retriever
web_retriever = DuckDuckGoRetriever()

# Combine FAISS + Web Search into Hybrid Retriever
hybrid_retriever = EnsembleRetriever(
    retrievers=[faiss_retriever, web_retriever],
    weights=[0.5, 0.5]   # adjust weighting
)

# -----------------------------------
# Define prompt for question-answering
# -----------------------------------
prompt = hub.pull("rlm/rag-prompt")

# -----------------------------------
# Define state for application
# -----------------------------------
class State(TypedDict):
    question: str
    context: List[Document]
    answer: str
    history: List[str]   # <-- Added memory

# -----------------------------------
# Define application steps
# -----------------------------------
def retrieve(state: State):
    retrieved_docs = hybrid_retriever.get_relevant_documents(state["question"])
    return {"context": retrieved_docs}

def generate(state: State):
    docs_content = "\n\n".join(doc.page_content for doc in state["context"])
    history_text = "\n".join(state.get("history", []))

    messages = prompt.invoke({
        "question": state["question"],
        "context": docs_content + "\n\nConversation history:\n" + history_text
    })

    response = llm.invoke(messages)

    new_history = state.get("history", []) + [
        f"Q: {state['question']}", f"A: {response.content}"
    ]

    return {"answer": response.content, "history": new_history}

# -----------------------------------
# Compile application
# -----------------------------------
graph_builder = StateGraph(State).add_sequence([retrieve, generate])
graph_builder.add_edge(START, "retrieve")
graph = graph_builder.compile()

# -----------------------------------
# Functions to save/load memory
# -----------------------------------
def save_memory(history, filename="chat_memory.json"):
    with open(filename, 'w') as f:
        json.dump(history, f)

def load_memory(filename="chat_memory.json"):
    if os.path.exists(filename):
        with open(filename, "r") as f:
            return json.load(f)
    return []

# -----------------------------------
# Small Talk Detector (Improved with Fuzzy Matching)
# -----------------------------------


def is_smalltalk(text: str) -> bool:
    smalltalk_phrases = [
        # Basic greetings
        "hello", "hi", "hey", "hiya", "yo", "sup", "wassup", "whatsup",
        "hey there", "hello there", "hi there", "greetings",
        "what's good", "what’s up", "what up",

        # Morning Variations
        "good morning", "morning", "gm", "mornin", "gud morning",
        "top of the morning", "morning buddy", "morning friend", "good day",

        # Afternoon Variations
        "good afternoon", "afternoon", "gud afternoon", "happy afternoon",

        # Evening Variations
        "good evening", "evening", "gud evening", "happy evening",

        # Night Variations
        "good night", "night", "gn", "nite", "gud night", "sweet dreams",

        # How are you style greetings
        "how are you", "how r u", "how you doing", "how’s it going",
        "how have you been", "what’s new", "how’s life",

        # Polite greetings
        "pleasure to meet you", "nice to meet you", "good to see you",
        "long time no see", "glad to see you", "warm greetings",

        # Multilingual Hellos
        "hola", "bonjour", "ciao", "hallo", "ola", "salut", "namaste",
        "konnichiwa", "ohayo", "konbanwa", "ni hao", "annyeong", "salaam",

        # Seasonal Greetings
        "happy new year", "merry christmas", "happy diwali", "happy eid",
        "happy holi", "happy pongal", "happy birthday"
    ]

    user_input = text.lower().strip()

    # 1) Exact match
    if user_input in smalltalk_phrases:
        return True

    # 2) Substring check
    if any(phrase in user_input for phrase in smalltalk_phrases):
        return True

    # 3) Fuzzy match
    for phrase in smalltalk_phrases:
        score = fuzz.ratio(user_input, phrase)
        if score >= 60:   # similarity threshold
            return True

    return False

# ------------------------------
# Flask App
# ------------------------------
app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    history = load_memory()
    answer = None
    question = None

    if request.method == "POST":
        question = request.form["question"]

        if question.lower() in ["exit", "quit"]:
            answer = "Chatbot stopped."
        elif is_smalltalk(question):
            # Direct Gemini smalltalk (no RAG)
            response = llm.invoke(f"User said: {question}. Reply naturally like a friendly chatbot.")
            answer = response.content
            history.append(f"Q: {question}")
            history.append(f"A: {answer}")
            save_memory(history)
        else:
            # RAG pipeline (retrievers + Gemini)
            result = graph.invoke({"question": question, "history": history})
            answer = result["answer"]
            history = result["history"]
            save_memory(history)

        return render_template("ragfile.html", question=question, answer=answer, history=history)

    return render_template("ragfile.html")

if __name__ == "__main__":
    app.run(debug=True)