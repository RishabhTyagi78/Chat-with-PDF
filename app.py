import streamlit as st
import os
import time
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings.base import Embeddings
from langchain.llms.base import LLM
from google import genai

# ---------------------------------------
# Load .env
# ---------------------------------------
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    st.error("Google API Key missing! Add GOOGLE_API_KEY in your .env file.")
    st.stop()

client = genai.Client(api_key=GOOGLE_API_KEY)

# ---------------------------------------
# Custom Embeddings (NEW Google-GenAI SDK)
# ---------------------------------------

class GeminiEmbeddings(Embeddings):
    def embed_documents(self, texts):
        embeddings = []
        for txt in texts:
            result = client.models.embed_content(
                model="models/text-embedding-004",
                contents=[txt]
            )
            embeddings.append(result.embeddings[0].values)
        return embeddings

    def embed_query(self, text):
        result = client.models.embed_content(
            model="models/text-embedding-004",
            contents=[text]
        )
        return result.embeddings[0].values


# ---------------------------------------
# Custom LLM Wrapper (NEW Gemini model)
# ---------------------------------------
class GeminiLLM(LLM):
    def _call(self, prompt, stop=None):
        result = client.models.generate_content(
            model="models/gemini-2.5-flash",
            contents=prompt
        )
        return result.text

    @property
    def _llm_type(self):
        return "gemini_25_flash"



# ---------------------------------------
# Helper Functions
# ---------------------------------------

def retry_with_backoff(func, max_retries=5, initial_delay=1):
    delay = initial_delay
    for attempt in range(max_retries):
        try:
            return func()
        except Exception as e:
            if "429" in str(e):
                time.sleep(delay)
                delay *= 2
            else:
                raise e


def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        reader = PdfReader(pdf)
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted
    return text


def get_text_chunks(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=500)
    return splitter.split_text(text)


def get_vector_store(text_chunks):
    embeddings = GeminiEmbeddings()
    vs = FAISS.from_texts(text_chunks, embeddings)
    vs.save_local("faiss_index")


def truncate_context(docs, max_tokens=30000):
    selected = []
    total = 0
    for d in docs:
        tokens = len(d.page_content.split())
        if total + tokens > max_tokens:
            break
        selected.append(d)
        total += tokens
    return selected


def generate_answer(docs, question):
    context = "\n\n".join([d.page_content for d in docs])

    prompt = f"""
    Use ONLY the following context to answer the question.

    Context:
    {context}

    Question:
    {question}

    Answer clearly and in detail:
    """

    llm = GeminiLLM()
    return llm(prompt)


def user_input(user_question):
    embeddings = GeminiEmbeddings()

    try:
        db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    except:
        st.error("Vector store not found. Upload and process PDFs first.")
        return

    docs = db.similarity_search(user_question, k=5)
    docs = truncate_context(docs)

    response = retry_with_backoff(lambda: generate_answer(docs, user_question))

    st.markdown("### Reply:\n" + response)


# ---------------------------------------
# Streamlit App
# ---------------------------------------

def main():
    st.set_page_config(page_title="Chat with PDF (Gemini)", layout="wide")
    st.header("Chat with PDF using Gemini 1.5 Flash 💬")

    user_question = st.text_input("Ask a question about the PDF")

    if user_question:
        user_input(user_question)

    with st.sidebar:
        st.title("📁 Upload PDFs")
        pdf_docs = st.file_uploader("Upload PDF Files", accept_multiple_files=True)

        if st.button("Submit & Process"):
            with st.spinner("Processing PDFs..."):
                raw_text = get_pdf_text(pdf_docs)
                chunks = get_text_chunks(raw_text)
                get_vector_store(chunks)
                st.success("PDFs indexed successfully!")


if __name__ == "__main__":
    main()
