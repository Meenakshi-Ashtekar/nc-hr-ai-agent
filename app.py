import os
import docx
import requests
import gradio as gr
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

GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("Missing GOOGLE_API_KEY environment variable.")

DATA_DIR = "data"


def load_documents(data_dir: str):
    docs = []
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Create a '{data_dir}/' folder and add your HR policy PDF/DOCX files."
        )

    for filename in os.listdir(data_dir):
        path = os.path.join(data_dir, filename)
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
            print(f"Loaded website: {url}")
    except Exception as e:
        print(f"Warning: could not scrape {url}: {e}")

    if not docs:
        raise FileNotFoundError("No .pdf, .docx, or web content found.")
    return docs


docs = load_documents(DATA_DIR)
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
chunks = splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_db = Chroma.from_documents(documents=chunks, embedding=embeddings)
retriever = vector_db.as_retriever(search_kwargs={"k": 10})

qa_prompt = PromptTemplate(
    template="""You are an expert HR assistant representing the State of North Carolina.
Answer the question below based ONLY on the provided context. If the answer cannot be found in the context, say "I cannot find the answer in the provided policy documents." Do not make up an answer.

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


def format_docs(d_list):
    return "\n\n".join(doc.page_content for doc in d_list)


condense_chain = condense_prompt | llm | StrOutputParser()

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | qa_prompt
    | llm
    | StrOutputParser()
)


def chat_with_hr_bot(message, history):
    try:
        if history:
            formatted_history = "\n".join(
                f"User: {turn[0]}\nAssistant: {turn[1]}"
                for turn in history[-4:]
                if isinstance(turn, (list, tuple)) and len(turn) == 2
            )
            standalone_query = condense_chain.invoke(
                {
                    "chat_history": formatted_history,
                    "question": message,
                }
            ).strip()
        else:
            standalone_query = message

        return rag_chain.invoke(standalone_query)
    except Exception as e:
        return f"Error querying knowledge base: {e}"


demo = gr.ChatInterface(
    fn=chat_with_hr_bot,
    title="North Carolina HR Leave Assistant 🌲",
    description="Ask questions about State of North Carolina Leave policies, Holiday Pay, STD/LTD, or FMLA eligibility.",
    examples=[
        "What are the eligibility requirements for the Family and Medical Leave Policy?",
        "How many hours of service do I need to qualify for FMLA?",
        "How does Holiday Premium Pay work?",
    ],
)

if __name__ == "__main__":
    demo.launch()