import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import random

# Function to extract text from uploaded PDFs
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

# Function to split text into chunks
def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_text(text)
    return chunks

# Function to generate flashcards
def generate_flashcards(text_chunks, num_cards=5):
    flashcards = []
    for _ in range(num_cards):
        chunk = random.choice(text_chunks)
        question = f"What is this text about?\n\n{chunk[:300]}..."  # Display a part of the chunk as the question
        answer = chunk  # Full chunk as the answer
        flashcards.append((question, answer))
    return flashcards

# Function to display flashcards
def display_flashcards(flashcards):
    st.title("Flashcards from PDF 📚")

    if "flashcard_index" not in st.session_state:
        st.session_state["flashcard_index"] = 0

    if "show_answer" not in st.session_state:
        st.session_state["show_answer"] = False

    if st.session_state["flashcard_index"] < len(flashcards):
        current_flashcard = flashcards[st.session_state["flashcard_index"]]

        st.subheader("Question:")
        st.write(current_flashcard[0])

        if st.session_state["show_answer"]:
            st.subheader("Answer:")
            st.write(current_flashcard[1])

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Show Answer"):
                st.session_state["show_answer"] = True
        with col2:
            if st.button("Next Flashcard"):
                st.session_state["flashcard_index"] += 1
                st.session_state["show_answer"] = False  # Reset answer visibility for next flashcard
    else:
        st.success("You've completed all flashcards! 🎉")
        if st.button("Restart Flashcards"):
            st.session_state["flashcard_index"] = 0
            st.session_state["show_answer"] = False

# Main function for the Streamlit app
def main():
    st.set_page_config(page_title="PDF Flashcards", layout="wide")
    st.header("Flashcards with PDF 💡")

    # Sidebar for PDF upload and processing
    with st.sidebar:
        st.title("Menu")
        pdf_docs = st.file_uploader("Upload PDF Files", accept_multiple_files=True)
        if st.button("Process PDFs"):
            with st.spinner("Processing..."):
                raw_text = get_pdf_text(pdf_docs)
                text_chunks = get_text_chunks(raw_text)
                st.session_state["text_chunks"] = text_chunks
                st.success("PDF processed successfully!")

    # Display Flashcard Mode if text chunks are ready
    if "text_chunks" in st.session_state:
        if st.button("Flashcard Mode"):
            st.session_state["flashcards"] = generate_flashcards(st.session_state["text_chunks"])
            display_flashcards(st.session_state["flashcards"])
    else:
        st.warning("Upload and process a PDF file first!")

if __name__ == "__main__":
    main()
