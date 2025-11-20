# RAG Evolution — Advanced QA & RAG Series

A hands-on lab of modern **Retrieval-Augmented Generation (RAG)** techniques—built to compare strategies side-by-side on the same stack. Spin it up, pick a strategy, ask questions, and measure the difference.

> Strategies included: **Simple RAG w/ Memory, Corrective RAG (CRAG), Adaptive RAG, Self-RAG, Fusion RAG, Speculative RAG, Agentic RAG, HyDE**.

---

## 🧭 Table of Contents

* [Features](#features)
* [Architecture](#architecture)
* [Quickstart](#quickstart)
* [Data & Vector DB](#data--vector-db)
* [Usage](#usage)
* [Strategies](#strategies)
* [Project Structure](#project-structure)
* [Config & Environment](#config--environment)
* [Troubleshooting](#troubleshooting)
* [Contributing](#contributing)
* [License](#license)

---

## ✨ Features

* Pluggable **RAG strategies** behind a common interface.
* **Chroma** vector store (synthetic dataset generator included).
* One-command **local app**: choose a strategy, ask a question.
* Clear separation of **data processing** vs **inference**.
* Easy to extend with your own documents.

---

## 🏗️ Architecture

```
User Query
   │
   ▼
[Strategy Router / Menu]
   │
   ├── Simple RAG + Memory
   ├── Corrective RAG (grader + re-retrieval)
   ├── Adaptive RAG (complexity-based)
   ├── Self-RAG (reflect + verify)
   ├── Fusion RAG (multi-source/results fusion)
   ├── Speculative RAG (drafter + verifier)
   ├── Agentic RAG (planner/researcher/synthesizer)
   └── HyDE (hypothetical doc embeddings)
   │
   ▼
Retriever (Chroma) ⇄ Embeddings
   │
   ▼
Generator (LLM)
   │
   ▼
Answer (+ optional citations/notes)
```

---

## ⚡ Quickstart

```bash
# Clone
git clone https://github.com/Farzad-R/Advanced-QA-and-RAG-Series.git
cd rag-evolution

# Create new environment with Python 3.11
python3.11 -m venv venv

# Activate
source venv/bin/activate
# (Windows PowerShell) .\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

---

## 📚 Data & Vector DB

You have two options:

### 1) Generate a synthetic vector DB (quick demo)

```bash
# From project root
python src/data_processor.py
```

### 2) Use your own documents

* Add your docs to the appropriate `data/` location (see project structure).
* Build a Chroma vector DB from your docs.
  *(If you need a walkthrough, see my other RAG projects for doc ingestion → Chroma build steps.)*

---

## ▶️ Usage

Run the app and choose a strategy from the menu:

```bash
# From project root
python src/app.py
```

* Select the desired **RAG strategy**.
* Ask your question.
* Review the model’s response (and optional notes/citations depending on strategy).

---

## 🧪 Strategies

| Technique                 | What it adds                                    | Typical win                       |
| ------------------------- | ----------------------------------------------- | --------------------------------- |
| **Simple RAG w/ Memory**  | Session/user context recall                     | Personalization & coherence       |
| **Corrective RAG (CRAG)** | Grade retrieved docs, re-retrieve if weak       | Reliability on incomplete corpora |
| **Adaptive RAG**          | Vary retrieval depth by query complexity        | Efficiency & responsiveness       |
| **Self-RAG**              | Reflect, decide to retrieve, verify claims      | Factual robustness                |
| **Fusion RAG**            | Multi-retrieval + result fusion                 | Coverage of siloed sources        |
| **Speculative RAG**       | Small model drafts, large model verifies        | Speed at scale, cost control      |
| **Agentic RAG**           | Planner/Researcher/Synthesizer (+ tools)        | Multi-step reasoning & tools      |
| **HyDE**                  | Generate hypothetical answer → embed → retrieve | Zero-shot recall, quirky phrasing |

---

## 📁 Project Structure

```
rag-evolution/
├─ src/
│ ├─ rag_techniques/
│ │ ├─ adaptive_rag.py
│ │ ├─ agentic_rag.py
│ │ ├─ conversational_rag.py
│ │ ├─ corrective_rag.py
│ │ ├─ fusion_rag.py
│ │ ├─ hyde_rag.py
│ │ ├─ speculative_rag.py
│ │ └─ standard_rag.py
│ ├─ app.py                      # Entry point: select strategy & Q&A loop
│ └─ data_processor.py           # Build synthetic dataset & Chroma index
├─ configs/
│ └─ config.yml                  # Global config (model, retriever, paths)
├─ data/
│ └─ chroma_db/                  # Chroma persistent store
├─ requirements.txt
├─ README.md
├─ .here                         # Required for using pyprojroot
├─ queries.txt                   # Sample queries
├─ references.txt                # Sources/links used while implementing
└─ .env.example                  # Environment template
```

---

## 🔧 Config & Environment

If your strategies require model/provider keys, export them before running:

```bash
# Example (adjust to your provider)
export OPENAI_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxx
# or
export ANTHROPIC_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxxx
# or
export COHERE_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

You can also place them in a local `.env` and load via your preferred method.

---

## 🛠️ Troubleshooting

* **Module not found / imports:** Ensure you’re running from project root and the venv is active.
* **No results from retriever:** Build the vector DB first (`python src/data_processor.py`) or ingest your docs.
* **API errors:** Verify your API key is exported and your account has access to the selected model.

---

## 🤝 Contributing

PRs welcome! Ideas that help:

* Add a new strategy or a variant/ablation.
* Plug in evaluation (latency, accuracy, token cost).
* Add ingestion pipelines for new formats (PDF, HTML, Slack, Jira, etc.).

Open an issue to discuss major changes before submitting a PR.

---

**Have fun experimenting!**
Pick a strategy, ask a question, and see how retrieval choices shape answers.



-----------*****************************************************
-----------*****************************************************
-----------*****************************************************

##PDF Upload and Processing Implementation Plan
Overview
Add comprehensive PDF processing capabilities to the RAG application with both UI upload and batch processing options.

Proposed Changes
Component 1: PDF Processor Module
[NEW] 
pdf_processor.py
Purpose: Core PDF processing functionality for text extraction, chunking, and ChromaDB storage.

Key Features:

PDF text extraction using pypdf
Smart text chunking with configurable size and overlap
Batch embedding generation using Gemini
ChromaDB collection management for user PDFs
Metadata tracking (filename, page numbers, upload date)
Main Classes:

PDFProcessor: Handles all PDF processing operations
extract_text_from_pdf(pdf_path): Extract text from PDF file
chunk_text(text, chunk_size, overlap): Split text into overlapping chunks
process_pdf_file(pdf_path): Complete processing pipeline for single PDF
process_pdf_batch(pdf_folder): Process multiple PDFs from folder
add_to_chromadb(chunks, metadata): Store in vector database
Component 2: Gradio UI Enhancement
[MODIFY] 
app.py
Changes:

Add new tab: "📤 Upload PDFs" alongside "🔬 RAG Playground"
Upload interface components:
File upload widget (supports multiple PDFs)
Collection name input (default: "user_pdfs")
Chunk size slider (default: 1000)
Chunk overlap slider (default: 200)
Process button
Status/progress display
Success/error messages
Update dataset dropdown: Add "user_pdfs" to available datasets in RAG Playground
Add PDF management tab: View/delete uploaded PDFs
User Flow:

User selects PDF files
Optionally configures chunking parameters
Clicks "Process PDFs"
Real-time status updates during processing
Success confirmation with document count
PDFs immediately available for querying
Component 3: Batch Processing Script
[NEW] 
batch_pdf_upload.py
Purpose: Standalone CLI script for batch processing PDFs from a folder.

Features:

Scan directory for PDF files (recursive option)
Process all PDFs in batch
Progress bar with file count
Error handling and logging
Summary report at completion
Usage:

python batch_pdf_upload.py --folder "path/to/pdfs" --collection "my_docs"
Arguments:

--folder: Path to folder containing PDFs (required)
--collection: ChromaDB collection name (default: "user_pdfs")
--chunk-size: Chunk size in characters (default: 1000)
--overlap: Overlap between chunks (default: 200)
--recursive: Scan subdirectories (flag)
Component 4: Dependencies
[MODIFY] 
requirements.txt
Add:

pypdf>=4.0.0
Verification Plan
Automated Tests
Unit tests for PDF processor:

Test text extraction from sample PDFs
Verify chunking logic with known inputs
Test ChromaDB integration
UI functionality:

Upload single PDF via UI
Upload multiple PDFs via UI
Verify files appear in dataset dropdown
Query uploaded documents
Manual Verification
Batch processing:

Create test folder with 5-10 PDFs
Run batch script
Verify all PDFs processed
Check ChromaDB collection
End-to-end flow:

Upload PDF via UI
Select "user_pdfs" dataset in RAG Playground
Ask questions about uploaded content
Verify accurate retrieval and responses
Error handling:

Test with corrupted PDF
Test with image-only PDF (no text)
Test with very large PDF
Verify graceful error messages
Implementation Notes
Text Chunking Strategy
Default chunk size: 1000 characters (configurable)
Overlap: 200 characters to preserve context across chunks
Smart splitting: Prefer sentence boundaries when possible
Metadata: Track source page numbers for citation
ChromaDB Collection Design
Collection name: user_pdfs (default, user-configurable)
Metadata fields:
filename: Original PDF filename
page_number: Source page(s)
upload_date: Timestamp
chunk_index: Position in document
total_chunks: Total chunks from this PDF
Performance Considerations
Batch embedding: Process embeddings in batches of 10 to avoid rate limits
Memory management: Process large PDFs in streaming mode
Progress tracking: Real-time updates for better UX