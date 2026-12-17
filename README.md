# Intelligent Document Assistant

A Retrieval-Augmented Generation (RAG) application that lets users upload a PDF document and ask questions about its contents. The application retrieves a relevant text section using semantic embeddings and FAISS, then generates an answer with Google's FLAN-T5 model.

## Features

- Upload text-based PDF documents.
- Extract document text with PyPDF.
- Split the extracted text into sections or overlapping word chunks.
- Generate semantic embeddings with Sentence Transformers.
- Retrieve the closest matching chunk using FAISS vector search.
- Generate answers with `google/flan-t5-base`.
- Display the source section used for the answer.
- Return a fallback response when the retrieved result does not pass the relevance threshold.

## How It Works

1. **PDF upload:** The user uploads a PDF through the Streamlit interface.
2. **Text extraction:** PyPDF extracts readable text from the document.
3. **Chunking:** Numbered sections are used when detected; otherwise, the text is split into overlapping chunks.
4. **Embeddings:** `all-MiniLM-L6-v2` converts each chunk into a 384-dimensional embedding.
5. **Vector search:** FAISS performs L2-distance similarity search to retrieve the nearest chunk.
6. **Answer generation:** FLAN-T5 generates an answer using the retrieved text as context.
7. **Source display:** The application displays the retrieved section as the answer source.

## Technology Stack

| Component | Technology |
|---|---|
| User interface | Streamlit |
| PDF text extraction | PyPDF |
| Text embeddings | Sentence Transformers — `all-MiniLM-L6-v2` |
| Vector search | FAISS |
| Text generation | Hugging Face Transformers — `google/flan-t5-base` |
| Numerical processing | NumPy |
| Language | Python |

## Project Structure

```text
intelligent-document-assistant/
├── app.py
├── requirements.txt
└── README.md
```

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/bandapallijoshnasree71/intelligent-document-assistant.git
cd intelligent-document-assistant
```

### 2. Create and activate a virtual environment

**Windows**
```bash
python -m venv venv
venv\\Scripts\\activate
```

**macOS / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the application

```bash
streamlit run app.py
```

The first run downloads the embedding and text-generation models, so startup may take longer and requires an internet connection.

## Deployment

This project is structured for deployment on [Streamlit Community Cloud](https://share.streamlit.io/).

1. Sign in to Streamlit Community Cloud with GitHub.
2. Create a new app and select this repository.
3. Set the branch to `main` and the main file path to `app.py`.
4. Deploy the app.

Streamlit Cloud must install the packages listed in `requirements.txt`. Model downloads and memory usage can affect deployment time and availability.

## Current Limitations

- The application extracts embedded text; scanned or image-only PDFs may require OCR and are not currently supported.
- Section-based chunking is designed for documents with numbered headings. The fallback chunking is used when numbered sections are not detected.
- Retrieval currently uses one nearest chunk and a fixed L2-distance threshold. The threshold is a prototype setting and has not been calibrated for every document type.
- Answer quality depends on the PDF's text quality, chunking, retrieval relevance, and the language model.
- The application is a prototype and should not be used as the sole basis for legal, medical, financial, or other high-stakes decisions.

## Future Improvements

- Improve chunking for varied document layouts and heading formats.
- Calibrate retrieval thresholds and evaluate retrieval quality across a larger test set.
- Add multi-chunk retrieval and more robust source references, such as page numbers.
- Add OCR support for scanned PDFs.
- Add automated evaluation for answer relevance, faithfulness, and retrieval accuracy.

## Author

**Joshna Sree Bandapalli**

[GitHub Profile](https://github.com/bandapallijoshnasree71)
