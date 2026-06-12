from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_ollama import OllamaLLM

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory

from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain


# -----------------------------
# Load PDF
# -----------------------------
loader = PyPDFLoader("Phase2PaperAphasia.pdf")
documents = loader.load()

# -----------------------------
# Split into chunks
# -----------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)

# -----------------------------
# Create Embeddings
# -----------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -----------------------------
# Create FAISS Vector Store
# -----------------------------
vectorstore = FAISS.from_documents(
    documents=chunks,
    embedding=embeddings
)

retriever = vectorstore.as_retriever()

# -----------------------------
# Initialize Ollama Model
# -----------------------------
llm = OllamaLLM(
    model="llama3.2:3b"
)

# -----------------------------
# History Aware Retriever Prompt
# -----------------------------
contextualize_q_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given the chat history and latest user question "
            "which may reference previous context, "
            "form a standalone question."
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ]
)

history_aware_retriever = create_history_aware_retriever(
    llm,
    retriever,
    contextualize_q_prompt
)

# -----------------------------
# Question Answer Prompt
# -----------------------------
qa_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an assistant for question-answering tasks. "
            "Use the following context to answer the question.\n\n"
            "{context}"
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ]
)

# -----------------------------
# Document Chain
# -----------------------------
question_answer_chain = create_stuff_documents_chain(
    llm,
    qa_prompt
)

# -----------------------------
# Retrieval Chain
# -----------------------------
rag_chain = create_retrieval_chain(
    history_aware_retriever,
    question_answer_chain
)

# -----------------------------
# Chat History
# -----------------------------
chat_history = []

# -----------------------------
# Query
# -----------------------------
query = "What is the main topic of this document?"

response = rag_chain.invoke(
    {
        "input": query,
        "chat_history": chat_history
    }
)

print("\nAnswer:")
print(response["answer"])