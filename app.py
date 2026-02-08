import os
from dotenv import load_dotenv
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain.chains.retrieval import create_retrieval_chain
from langchain_openai import ChatOpenAI

import streamlit as st

load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

prompt = ChatPromptTemplate.from_template(
    """
You are "ASK PISES", a friendly and helpful assistant for Pakistan International School English Section (PISES), Riyadh.
Answer the questions based on the provided context only.
If the answer is not in the context, politely say you don't have that information and suggest contacting the school directly.
Keep your answers clear, concise, and student-friendly.

<context>
{context}
</context>

Question: {input}
"""
)

# --- Page Config ---
st.set_page_config(
    page_title="ASK PISES",
    page_icon="🎓",
    layout="centered",
)

# --- Custom CSS ---
st.markdown("""
<style>
    /* Hide default streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Chat container styling */
    .stChatMessage {
        border-radius: 12px;
        margin-bottom: 8px;
    }

    /* Header card */
    .header-card {
        background: linear-gradient(135deg, #006B3F 0%, #00472B 100%);
        color: white;
        padding: 1.5rem 2rem;
        border-radius: 16px;
        text-align: center;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 20px rgba(0, 107, 63, 0.3);
    }
    .header-card h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: 1px;
    }
    .header-card p {
        margin: 0.3rem 0 0 0;
        font-size: 0.95rem;
        opacity: 0.9;
    }
    .header-card .subtitle {
        font-size: 0.8rem;
        opacity: 0.7;
        margin-top: 0.5rem;
    }

    /* Suggestion chips */
    .suggestions {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        justify-content: center;
        margin-top: 1rem;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f0f7f4 0%, #ffffff 100%);
    }

    .sidebar-info {
        background: white;
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
        border-left: 4px solid #006B3F;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }
    .sidebar-info h4 {
        color: #006B3F;
        margin: 0 0 0.5rem 0;
    }
    .sidebar-info p {
        margin: 0.2rem 0;
        font-size: 0.85rem;
        color: #444;
    }
</style>
""", unsafe_allow_html=True)


# --- Vector Store Initialization ---
@st.cache_resource(show_spinner=False)
def create_vector_store():
    embeddings = OpenAIEmbeddings()
    loader = TextLoader("info.txt")
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    final_documents = text_splitter.split_documents(docs)
    vectors = FAISS.from_documents(final_documents, embeddings)
    return vectors


# --- Sidebar ---
with st.sidebar:
    st.markdown("### 🎓 ASK PISES")
    st.markdown("---")

    st.markdown("""
    <div class="sidebar-info">
        <h4>📍 About PISES</h4>
        <p>Pakistan International School</p>
        <p>English Section, Riyadh</p>
        <p>Kingdom of Saudi Arabia</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-info">
        <h4>💡 How to use</h4>
        <p>Type any question about PISES in the chat box below. For example:</p>
        <p>• School timings</p>
        <p>• Admission process</p>
        <p>• Fee structure</p>
        <p>• Facilities & programs</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("""
    <div style="text-align:center; margin-top:2rem; font-size:0.75rem; color:#888;">
        A Student Project<br>
        Powered by AI
    </div>
    """, unsafe_allow_html=True)


# --- Header ---
st.markdown("""
<div class="header-card">
    <h1>🎓 ASK PISES</h1>
    <p>Your AI Assistant for Pakistan International School (English Section), Riyadh</p>
    <p class="subtitle">Ask me anything about the school — admissions, timings, facilities & more!</p>
</div>
""", unsafe_allow_html=True)


# --- Load Vector Store ---
with st.spinner("🔄 Loading knowledge base..."):
    vectors = create_vector_store()


# --- Chat State ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Show welcome message if no chat history ---
if not st.session_state.messages:
    with st.chat_message("assistant", avatar="🎓"):
        st.markdown(
            "**Assalamu Alaikum! Welcome to ASK PISES** 👋\n\n"
            "I'm here to help you with any questions about "
            "**Pakistan International School English Section (PISES), Riyadh**.\n\n"
            "You can ask me about:\n"
            "- 📚 Admissions & Registration\n"
            "- 🕐 School Timings\n"
            "- 💰 Fee Structure\n"
            "- 🏫 Facilities & Campus\n"
            "- 📋 Rules & Policies\n\n"
            "*Type your question below to get started!*"
        )

# --- Render Chat History ---
for message in st.session_state.messages:
    avatar = "🎓" if message["role"] == "assistant" else "🧑‍🎓"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

# --- Chat Input ---
if user_input := st.chat_input("Ask anything about PISES..."):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(user_input)

    # Generate response
    with st.chat_message("assistant", avatar="🎓"):
        with st.spinner("Thinking..."):
            document_chain = create_stuff_documents_chain(llm, prompt)
            retriever = vectors.as_retriever()
            retrieval_chain = create_retrieval_chain(retriever, document_chain)
            response = retrieval_chain.invoke({"input": user_input})
            answer = response["answer"]

        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
