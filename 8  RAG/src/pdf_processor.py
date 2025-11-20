"""
PDF Processor Module
Handles PDF text extraction, chunking, and ChromaDB integration for the RAG application.
"""

import os
import re
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from pathlib import Path

import chromadb
from pypdf import PdfReader
from pyprojroot import here
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from load_config import APPConfig

APP_CONFIG = APPConfig().load()


class PDFProcessor:
    """Process PDF files for RAG: extract text, chunk, generate embeddings, and store in ChromaDB."""
    
    def __init__(self, collection_name: str = "user_pdfs"):
        """
        Initialize PDF processor with ChromaDB client and embeddings.
        
        Args:
            collection_name: Name of ChromaDB collection to store PDFs
        """
        self.collection_name = collection_name
        self.embeddings = GoogleGenerativeAIEmbeddings(model=APP_CONFIG.embedding_model)
        self.client = chromadb.PersistentClient(
            path=str(here(APP_CONFIG.chroma_db_path))
        )
        self.logs = []
        
    def _log(self, message: str):
        """Add log message with timestamp."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] {message}"
        self.logs.append(log_entry)
        print(log_entry)
    
    def extract_text_from_pdf(self, pdf_path: str) -> Tuple[str, Dict]:
        """
        Extract text from PDF file.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Tuple of (extracted_text, metadata_dict)
        """
        try:
            self._log(f"Extracting text from: {Path(pdf_path).name}")
            
            reader = PdfReader(pdf_path)
            total_pages = len(reader.pages)
            
            text_parts = []
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text()
                if text.strip():
                    text_parts.append(text)
            
            full_text = "\n\n".join(text_parts)
            
            metadata = {
                "filename": Path(pdf_path).name,
                "total_pages": total_pages,
                "file_size_bytes": os.path.getsize(pdf_path),
                "extracted_chars": len(full_text)
            }
            
            self._log(f"Extracted {len(full_text)} characters from {total_pages} pages")
            return full_text, metadata
            
        except Exception as e:
            self._log(f"ERROR extracting text: {str(e)}")
            raise
    
    def chunk_text(
        self, 
        text: str, 
        chunk_size: int = 1000, 
        overlap: int = 200
    ) -> List[str]:
        """
        Split text into overlapping chunks, preferring sentence boundaries.
        
        Args:
            text: Text to chunk
            chunk_size: Target size for each chunk (characters)
            overlap: Number of overlapping characters between chunks
            
        Returns:
            List of text chunks
        """
        if not text or not text.strip():
            return []
        
        # Clean the text
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Split into sentences (rough approximation)
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            # If adding this sentence doesn't exceed chunk_size, add it
            if len(current_chunk) + len(sentence) <= chunk_size:
                current_chunk += sentence + " "
            else:
                # Save current chunk if it has content
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                
                # Start new chunk
                # If overlap needed and we have previous content
                if overlap > 0 and current_chunk:
                    # Take last 'overlap' characters from current chunk
                    overlap_text = current_chunk[-overlap:].strip()
                    current_chunk = overlap_text + " " + sentence + " "
                else:
                    current_chunk = sentence + " "
        
        # Add final chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        self._log(f"Created {len(chunks)} chunks (size={chunk_size}, overlap={overlap})")
        return chunks
    
    def _batch_generate_embeddings(
        self, 
        texts: List[str], 
        batch_size: int = 10
    ) -> List[List[float]]:
        """
        Generate embeddings for texts in batches to avoid rate limits.
        
        Args:
            texts: List of texts to embed
            batch_size: Number of texts per batch
            
        Returns:
            List of embedding vectors
        """
        all_embeddings = []
        total_batches = (len(texts) + batch_size - 1) // batch_size
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_num = (i // batch_size) + 1
            
            self._log(f"Generating embeddings for batch {batch_num}/{total_batches}")
            
            batch_embeddings = self.embeddings.embed_documents(batch)
            all_embeddings.extend(batch_embeddings)
        
        return all_embeddings
    
    def process_pdf_file(
        self,
        pdf_path: str,
        chunk_size: int = 1000,
        overlap: int = 200
    ) -> Tuple[int, List[str]]:
        """
        Complete processing pipeline for a single PDF file.
        
        Args:
            pdf_path: Path to PDF file
            chunk_size: Target chunk size in characters
            overlap: Overlap between chunks
            
        Returns:
            Tuple of (number of chunks created, log messages)
        """
        self.logs = []
        
        try:
            # Extract text
            text, file_metadata = self.extract_text_from_pdf(pdf_path)
            
            if not text.strip():
                self._log("WARNING: No text extracted from PDF")
                return 0, self.logs
            
            # Chunk text
            chunks = self.chunk_text(text, chunk_size, overlap)
            
            if not chunks:
                self._log("WARNING: No chunks created")
                return 0, self.logs
            
            # Prepare metadata for each chunk
            documents = []
            metadatas = []
            
            for idx, chunk in enumerate(chunks):
                documents.append(chunk)
                metadatas.append({
                    "filename": file_metadata["filename"],
                    "chunk_index": idx,
                    "total_chunks": len(chunks),
                    "upload_date": datetime.now().isoformat(),
                    "total_pages": file_metadata["total_pages"]
                })
            
            # Add to ChromaDB
            self._add_to_chromadb(documents, metadatas)
            
            self._log(f"✓ Successfully processed {file_metadata['filename']}")
            return len(chunks), self.logs
            
        except Exception as e:
            self._log(f"ERROR processing PDF: {str(e)}")
            return 0, self.logs
    
    def _add_to_chromadb(self, documents: List[str], metadatas: List[Dict]):
        """
        Add documents to ChromaDB collection with embeddings.
        
        Args:
            documents: List of text chunks
            metadatas: List of metadata dicts for each chunk
        """
        try:
            # Get or create collection
            collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "User-uploaded PDF documents"}
            )
            
            self._log(f"Adding {len(documents)} chunks to collection '{self.collection_name}'")
            
            # Generate embeddings
            embeddings = self._batch_generate_embeddings(documents)
            
            # Generate IDs for each document
            ids = [f"{metadatas[i]['filename']}_{i}_{datetime.now().timestamp()}" 
                   for i in range(len(documents))]
            
            # Add to collection
            collection.add(
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
            
            self._log(f"✓ Added {len(documents)} documents to ChromaDB")
            
        except Exception as e:
            self._log(f"ERROR adding to ChromaDB: {str(e)}")
            raise
    
    def process_pdf_batch(
        self,
        pdf_folder: str,
        chunk_size: int = 1000,
        overlap: int = 200,
        recursive: bool = False
    ) -> Tuple[int, int, List[str]]:
        """
        Process multiple PDFs from a folder.
        
        Args:
            pdf_folder: Path to folder containing PDFs
            chunk_size: Target chunk size in characters
            overlap: Overlap between chunks
            recursive: Whether to search subdirectories
            
        Returns:
            Tuple of (files_processed, total_chunks, log_messages)
        """
        self.logs = []
        
        folder_path = Path(pdf_folder)
        if not folder_path.exists():
            self._log(f"ERROR: Folder not found: {pdf_folder}")
            return 0, 0, self.logs
        
        # Find PDF files
        if recursive:
            pdf_files = list(folder_path.rglob("*.pdf"))
        else:
            pdf_files = list(folder_path.glob("*.pdf"))
        
        if not pdf_files:
            self._log(f"No PDF files found in {pdf_folder}")
            return 0, 0, self.logs
        
        self._log(f"Found {len(pdf_files)} PDF files to process")
        
        total_chunks = 0
        successful_files = 0
        
        for pdf_file in pdf_files:
            try:
                num_chunks, _ = self.process_pdf_file(
                    str(pdf_file),
                    chunk_size,
                    overlap
                )
                
                if num_chunks > 0:
                    successful_files += 1
                    total_chunks += num_chunks
                    
            except Exception as e:
                self._log(f"ERROR processing {pdf_file.name}: {str(e)}")
                continue
        
        self._log(f"\n=== Batch Processing Complete ===")
        self._log(f"Files processed: {successful_files}/{len(pdf_files)}")
        self._log(f"Total chunks created: {total_chunks}")
        
        return successful_files, total_chunks, self.logs
    
    def get_collection_info(self) -> Optional[Dict]:
        """
        Get information about the current PDF collection.
        
        Returns:
            Dictionary with collection stats or None if collection doesn't exist
        """
        try:
            collection = self.client.get_collection(self.collection_name)
            count = collection.count()
            
            return {
                "name": self.collection_name,
                "document_count": count,
                "exists": True
            }
        except Exception:
            return {
                "name": self.collection_name,
                "document_count": 0,
                "exists": False
            }
    
    def delete_collection(self):
        """Delete the PDF collection from ChromaDB."""
        try:
            self.client.delete_collection(self.collection_name)
            self._log(f"✓ Deleted collection '{self.collection_name}'")
            return True
        except Exception as e:
            self._log(f"ERROR deleting collection: {str(e)}")
            return False


if __name__ == "__main__":
    # Example usage
    processor = PDFProcessor()
    info = processor.get_collection_info()
    print(f"Collection info: {info}")
