import os
import docx
import requests
import streamlit as st
from bs4 import BeautifulSoup
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

st.set_page_config(page_title="NC HR Leave Assistant", page_icon="🌲")
st.title("North Carolina HR Leave Assistant 🌲")
st.caption(
    "Ask questions about State of North Carolina Leave policies, Holiday Pay, STD/LTD, or FMLA eligibility."
)

GOOGLE_API_KEY = st.secrets.get("GOOGLE_API_KEY") or os.environ.get("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    st.error("Missing GOOGLE_API_KEY. Add it in Streamlit App Settings → Secrets.")
    st.stop()

DATA_DIR = "data"


def format_source_label(doc: Document) -> str:
    src = doc.metadata.get("source", "unknown")
    page = doc.metadata.get("page")
    if isinstance(page, int):
        return f"{src} (page {page + 1})"
    return src


def format_docs(d_list) -> str:
    formatted = []
    for doc in d_list:
        label = format_source_label(doc)
        formatted.append(f"\n{doc.page_content}")
    return "\n\n".join(formatted)


@st.cache_resource(show_spinner="Loading NC HR policy documents...")
def build_rag_pipeline():
    docs = []
    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(
            f"Missing '{DATA_DIR}/' folder containing your HR policy PDF/DOCX files."
        )

    for filename in os.listdir(DATA_DIR):
        path = os.path.join(DATA_DIR, filename)
        if filename.lower().endswith(".pdf"):
            docs.extend(PyPDFLoader(path).load())
        elif filename.lower().endswith(".docx"):
            d = docx.Document(path)
            text = "\n".join(p.text for p in d.paragraphs if p.text.strip())
            docs.append(Document(page_content=text, metadata={"source": filename}))

    url = "https://oshr.nc.gov"
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        paragraphs = soup.find_all(["p", "h1", "h2", "h3"])
        web_text = "\n".join(
            p.get_text().strip() for p in paragraphs if p.get_text().strip()
        )
        if web_text:
            docs.append(
                Document(
                    page_content=web_text,
                    metadata={"source": url, "type": "web_scraped"},
                )
            )
    except Exception:
        pass

    if not docs:
        raise FileNotFoundError("No .pdf, .docx, or web content found.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_db = Chroma.from_documents(documents=chunks, embedding=embeddings)
    retriever = vector_db.as_retriever(search_kwargs={"k": 10})

    qa_prompt = PromptTemplate(
        template="""You are an expert HR assistant representing the State of North Carolina.
Answer the question below based ONLY on the provided context. If the answer cannot be found in the context, say "I cannot find the answer in the provided policy documents." Do not make up an answer.
Include inline or end-of-answer references using the exact labels from Context. Only cite sources that appear in Context.

Context:
{context}

Question: {question}

Helpful and Accurate Answer:""",
        input_variables=["context", "question"],
    )

    condense_prompt = PromptTemplate(
        template="""Given the chat history and a follow-up question, rewrite the follow-up question as a clear, standalone search query. Expand abbreviations like PPL, FMLA, STD, or LTD if needed. Do NOT answer the question—only return the rewritten query.

Chat History:
{chat_history}

Follow-up Question: {question}

Standalone Search Query:""",
        input_variables=["chat_history", "question"],
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=GOOGLE_API_KEY,
    )

    condense_chain = condense_prompt | llm | StrOutputParser()
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | qa_prompt
        | llm
        | StrOutputParser()
    )
    return condense_chain, retriever, rag_chain


condense_chain, retriever, rag_chain = build_rag_pipeline()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for src in msg["sources"]:
                    st.markdown(f"- {src}")

if prompt := st.chat_input("Ask about NC Leave policies, PPL, FMLA, or Holiday Pay..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        sources = []
        try:
            history_pairs = st.session_state.messages[:-1][-8:]
            if history_pairs:
                formatted_history = "\n".join(
                    f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
                    for m in history_pairs
                )
                standalone_query = condense_chain.invoke(
                    {"chat_history": formatted_history, "question": prompt}
                ).strip()
            else:
                standalone_query = prompt

            retrieved_docs = retriever.invoke(standalone_query)
            seen = set()
            for doc in retrieved_docs:
                label = format_source_label(doc)
                if label not in seen:
                    seen.add(label)
                    sources.append(label)

            answer = rag_chain.invoke(standalone_query)
        except Exception as e:
            answer = f"Error querying knowledge base: {e}"

        st.markdown(answer)
        if sources:
            with st.expander("Sources"):
                for src in sources:
                    st.markdown(f"- {src}")

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
