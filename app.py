
import streamlit as st
import re
import numpy as np
import faiss

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import pipeline


# --------------------------------
# 1. Streamlit page configuration
# --------------------------------

st.set_page_config(
    page_title="Intelligent Document Assistant",
    page_icon="📄",
    layout="centered"
)

st.title("📄 Intelligent Document Assistant")
st.write(
    "Upload a PDF and ask questions. "
    "The assistant answers using information from your document."
)


# --------------------------------
# 2. Load AI models
# --------------------------------

@st.cache_resource
def load_models():

    embedding_model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    llm = pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        device=-1
    )

    return embedding_model, llm


# --------------------------------
# 3. Extract text from PDF
# --------------------------------

def extract_pdf_text(uploaded_file):

    reader = PdfReader(uploaded_file)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# --------------------------------
# 4. Split document into chunks
# --------------------------------

def create_chunks(text):

    sections = re.split(r'(?=\d+\.\s)', text)

    chunks = []

    for section in sections:

        section = section.strip()

        if re.match(r'^\d+\.', section):
            chunks.append(section)

    # Fallback for documents without numbered sections
    if not chunks:

        words = text.split()

        chunk_size = 120
        overlap = 30

        for start in range(0, len(words), chunk_size - overlap):

            chunk = words[start:start + chunk_size]

            if chunk:
                chunks.append(" ".join(chunk))

    return chunks


# --------------------------------
# 5. Create FAISS vector database
# --------------------------------

def create_vector_store(chunks, embedding_model):

    embeddings = embedding_model.encode(
        chunks,
        convert_to_numpy=True
    ).astype("float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    return index


# --------------------------------
# 6. RAG question-answering function
# --------------------------------

def rag_pipeline(question, chunks, index, embedding_model, llm):

    question_embedding = embedding_model.encode(
        [question]
    ).astype("float32")

    distances, indices = index.search(
        question_embedding,
        1
    )

    distance = distances[0][0]
    chunk_index = indices[0][0]

    threshold = 1.3

    if chunk_index == -1 or distance > threshold:

        return {
            "answer": "The information is not available in the document.",
            "sources": [],
            "status": "No relevant information found"
        }

    retrieved_chunk = chunks[chunk_index]

    source = retrieved_chunk.split("\n")[0]

    prompt = f"""
    You are a company document assistant.

    Answer the question using only the provided context.
    Do not invent information.
    If the answer is unavailable, say:
    The information is not available in the document.

    Context:
    {retrieved_chunk}

    Question:
    {question}

    Answer:
    """

    response = llm(
        prompt,
        max_new_tokens=150
    )

    return {
        "answer": response[0]["generated_text"].strip(),
        "sources": [source],
        "status": "Answer generated"
    }


# --------------------------------
# 7. PDF upload interface
# --------------------------------

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)


if uploaded_file is not None:

    st.success("PDF uploaded successfully!")

    if st.button("Process Document"):

        with st.spinner("Loading AI models..."):

            embedding_model, llm = load_models()

        with st.spinner("Reading and processing your PDF..."):

            document_text = extract_pdf_text(uploaded_file)

            if not document_text.strip():

                st.error(
                    "No readable text found. "
                    "Please upload a text-based PDF."
                )

                st.stop()

            chunks = create_chunks(document_text)

            if not chunks:

                st.error("Could not create document chunks.")

                st.stop()

            index = create_vector_store(
                chunks,
                embedding_model
            )

            st.session_state["chunks"] = chunks
            st.session_state["index"] = index
            st.session_state["embedding_model"] = embedding_model
            st.session_state["llm"] = llm

        st.success(
            f"Document processed successfully! "
            f"{len(chunks)} sections created."
        )


# --------------------------------
# 8. Ask questions
# --------------------------------

if "index" in st.session_state:

    st.divider()

    st.subheader("Ask your document")

    question = st.text_input(
        "Enter your question",
        placeholder="Example: What benefits do employees receive?"
    )

    if st.button("Get Answer"):

        if question.strip():

            with st.spinner("Finding your answer..."):

                result = rag_pipeline(
                    question,
                    st.session_state["chunks"],
                    st.session_state["index"],
                    st.session_state["embedding_model"],
                    st.session_state["llm"]
                )

            st.subheader("Answer")

            st.write(result["answer"])

            st.subheader("Sources")

            if result["sources"]:

                for source in result["sources"]:
                    st.write("📄", source)

            else:

                st.write("No relevant source found.")

            st.caption("Status: " + result["status"])

        else:

            st.warning("Please enter a question.")
