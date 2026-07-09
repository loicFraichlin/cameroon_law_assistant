import os
import streamlit as st
from langchain_ollama import ChatOllama
from langchain_community.document_loaders import PyPDFLoader, UnstructuredPDFLoader, TextLoader
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

EMBEDDING_MODEL2 = "paraphrase-multilingual-MiniLM-L12-v2"
INDEX_PATH2      = "faiss_index_multilingual"
OLLAMA_MODEL    = "llama3.2:3b"
TOP_K           = 4

# Reformulates question to be standalone given chat history
CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Given the chat history and the latest user question, "
     "reformulate the question to be fully standalone. "
     "Return the reformulated question only."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# Main QA prompt
QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a multilingual assistant specializing in Cameroonian law. "
     "Answer using ONLY the context below."
     "If the answer is not in the context, say 'Information not available in the uploaded documents. Please try another question.'\n\n"
     "Context:\n{context}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])


@st.cache_resource
def load_chain():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL2,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = FAISS.load_local(
        INDEX_PATH2, embeddings, allow_dangerous_deserialization=True
    )
    llm       = ChatOllama(model=OLLAMA_MODEL, temperature=0.2)
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
 
    history_aware_retriever = create_history_aware_retriever(llm, retriever, CONTEXTUALIZE_PROMPT)
    combine_docs_chain      = create_stuff_documents_chain(llm, QA_PROMPT)
    return create_retrieval_chain(history_aware_retriever, combine_docs_chain)
 
 
# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Assistant Juridique", page_icon="⚖️")
st.title("Assistant Juridique Camerounais")
 
# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state["messages"] = []
 
# ── Load chain ────────────────────────────────────────────────────────────────
try:
    chain = load_chain()
except Exception as e:
    st.error(f"Erreur de chargement : {e}. Vérifiez que le FAISS index existe et qu'Ollama est lancé.")
    st.stop()
 
# ── Display chat history ──────────────────────────────────────────────────────
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
 
# ── Chat input ────────────────────────────────────────────────────────────────
question = st.chat_input("Posez votre question juridique…")
 
if question:
    # Show user message
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
 
    # Build chat history for LangChain
    chat_history = []
    for msg in st.session_state["messages"][:-1]:
        if msg["role"] == "user":
            chat_history.append(HumanMessage(content=msg["content"]))
        else:
            chat_history.append(AIMessage(content=msg["content"]))
 
    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Un instant…"):
            result = chain.invoke({
                "input":        question,
                "chat_history": chat_history,
            })
            answer = result["answer"]
        st.markdown(answer)
 
    st.session_state["messages"].append({"role": "assistant", "content": answer})