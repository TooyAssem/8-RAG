"""
Batch PDF Upload Script
Process multiple PDFs from a folder and add them to ChromaDB for RAG querying.

Usage:
    python batch_pdf_upload.py --folder "path/to/pdfs" [options]
    
Examples:
    # Process all PDFs in a folder
    python batch_pdf_upload.py --folder "./documents"
    
    # Use custom collection name and chunking parameters
    python batch_pdf_upload.py --folder "./docs" --collection "my_pdfs" --chunk-size 1500 --overlap 300
    
    # Process PDFs recursively in subdirectories
    python batch_pdf_upload.py --folder "./docs" --recursive
"""

import argparse
import sys
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from pdf_processor import PDFProcessor


def main():
    parser = argparse.ArgumentParser(
        description="Batch process PDF files and add them to ChromaDB for RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --folder ./documents
  %(prog)s --folder ./docs --collection my_pdfs --chunk-size 1500
  %(prog)s --folder ./docs --recursive
        """
    )
    
    parser.add_argument(
        "--folder",
        required=True,
        help="Path to folder containing PDF files"
    )
    
    parser.add_argument(
        "--collection",
        default="user_pdfs",
        help="Name of ChromaDB collection to store PDFs (default: user_pdfs)"
    )
    
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
        help="Target size for text chunks in characters (default: 1000)"
    )
    
    parser.add_argument(
        "--overlap",
        type=int,
        default=200,
        help="Number of overlapping characters between chunks (default: 200)"
    )
    
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search for PDFs in subdirectories recursively"
    )
    
    args = parser.parse_args()
    
    # Validate folder exists
    if not Path(args.folder).exists():
        print(f"❌ Error: Folder not found: {args.folder}")
        sys.exit(1)
    
    # Initialize processor
    print(f"\n{'='*60}")
    print(f"  Batch PDF Upload")
    print(f"{'='*60}")
    print(f"Folder: {args.folder}")
    print(f"Collection: {args.collection}")
    print(f"Chunk Size: {args.chunk_size}")
    print(f"Overlap: {args.overlap}")
    print(f"Recursive: {args.recursive}")
    print(f"{'='*60}\n")
    
    processor = PDFProcessor(collection_name=args.collection)
    
    # Process PDFs
    files_processed, total_chunks, logs = processor.process_pdf_batch(
        pdf_folder=args.folder,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        recursive=args.recursive
    )
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"  Summary")
    print(f"{'='*60}")
    print(f"Files Successfully Processed: {files_processed}")
    print(f"Total Chunks Created: {total_chunks}")
    print(f"Collection Name: {args.collection}")
    print(f"{'='*60}\n")
    
    if files_processed > 0:
        print(f"✅ Success! Your PDFs are now ready for querying.")
        print(f"   Use dataset '{args.collection}' in the RAG Playground.")
    else:
        print(f"⚠️  No files were processed successfully.")
        print(f"   Check the logs above for errors.")
    
    print()


if __name__ == "__main__":
    main()
