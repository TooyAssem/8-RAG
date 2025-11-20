import uuid
import gradio as gr
from datetime import datetime
from dotenv import load_dotenv
import os
from pathlib import Path

# Import all RAG techniques
from rag_techniques.standard_rag import StandardRAG
from rag_techniques.conversational_rag import ConversationalRAG
from rag_techniques.fusion_rag import FusionRAG
from rag_techniques.hyde_rag import HydeRAG
from rag_techniques.self_rag import SelfRAG
from rag_techniques.adaptive_rag import AdaptiveRAG
from rag_techniques.corrective_rag import CorrectiveRAG
from rag_techniques.agentic_rag import AgenticRAG
from rag_techniques.speculative_rag import SpeculativeRAG

# Import PDF processor
from pdf_processor import PDFProcessor

load_dotenv()

# Check for GOOGLE_API_KEY
if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY environment variable not set")


class RAGPlayground:
    def __init__(self):
        # Initialize all RAG techniques
        self.techniques = {
            "Standard (Naive) RAG": StandardRAG(),
            "RAG with Memory (Conversational)": ConversationalRAG(),
            "Fusion RAG": FusionRAG(),
            "HyDE (Hypothetical Doc Embedding)": HydeRAG(),
            "Self-RAG": SelfRAG(),
            "Adaptive RAG": AdaptiveRAG(),
            "Corrective RAG (CRAG)": CorrectiveRAG(),
            "Agentic RAG": AgenticRAG(),
            "Speculative RAG": SpeculativeRAG()
        }

        self.current_logs = []
        self.conversation_history = {}

        self.rag_techniques = [
            "Standard (Naive) RAG",
            "RAG with Memory (Conversational)",
            "Fusion RAG",
            "HyDE (Hypothetical Doc Embedding)",
            "Self-RAG",
            "Adaptive RAG",
            "Corrective RAG (CRAG)",
            "Agentic RAG",
            "Speculative RAG"
        ]

    def get_response(self, history, message, technique, dataset, session_id):
        if not message.strip():
            return "", history

        try:
            # Check if technique is implemented
            if technique in self.techniques:
                # Get the technique instance and process query
                technique_instance = self.techniques[technique]

                # Handle different method signatures for different techniques
                if hasattr(technique_instance, 'process_query'):
                    if technique == "RAG with Memory (Conversational)":
                        # Conversational RAG needs session history
                        session_history = self.conversation_history.get(
                            session_id, [])
                        response, logs = technique_instance.process_query(
                            message, dataset, session_history)

                        # Update conversation history
                        session_history.append(
                            {"user": message, "assistant": response})
                        self.conversation_history[session_id] = session_history
                    else:
                        # Standard process_query method
                        response, logs = technique_instance.process_query(
                            message, dataset)
                else:
                    # Fallback method name
                    response, logs = technique_instance.generate_response(
                        message, dataset)

            else:
                # Technique not implemented yet
                response = f"🚧 {technique} coming soon..."
                logs = [
                    f"[{datetime.now().strftime('%H:%M:%S')}] INFO: {technique} not implemented yet"]

            self.current_logs = logs

        except Exception as e:
            response = f"Error: {str(e)}"
            error_log = f"[{datetime.now().strftime('%H:%M:%S')}] ERROR: {str(e)}"
            self.current_logs = [error_log]
            print(f"Error in RAG processing: {e}")  # Debug print

        history.append([message, response])
        return "", history

    def clear_conversation_history(self, session_id):
        """Clear conversation history for a specific session"""
        if session_id in self.conversation_history:
            del self.conversation_history[session_id]
        return "<div class='logs-panel'>Logs will appear here after processing...</div>"


rag_playground = RAGPlayground()

# Updated CSS with dark theme for logs
custom_css = """
.tall-button { 
    height: 85px !important; 
    font-size: 16px !important; 
}
.logs-panel {
    max-height: 400px !important; 
    overflow-y: auto !important; 
    font-family: 'Courier New', monospace !important; 
    font-size: 13px !important;
    background-color: #1a1a1a !important; 
    color: #00ff00 !important; 
    padding: 15px !important; 
    border-radius: 8px !important; 
    border: 2px solid #333333 !important;
    line-height: 1.4 !important;
    white-space: pre-wrap !important;
}
.logs-panel * {
    color: #00ff00 !important;
    background-color: transparent !important;
    margin-bottom: 3px !important;
}
"""

with gr.Blocks(css=custom_css, title="RAG Playground") as demo:
    session_id = gr.State(str(uuid.uuid4()))

    with gr.Tabs():
        with gr.TabItem("🔬 RAG Playground"):
            # Session info
            session_display = gr.Markdown()
            demo.load(
                lambda s: f"**Session ID:** `{s}`", inputs=session_id, outputs=session_display)

            with gr.Row():
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(
                        [],
                        height=500,
                        show_copy_button=True,
                        label="RAG Response",
                        avatar_images=None
                    )
                with gr.Column(scale=2):
                    logs_output = gr.HTML(
                        value='<div class="logs-panel">Logs will appear here...</div>',
                        label="Process Logs"
                    )

            with gr.Row():
                input_txt = gr.Textbox(
                    lines=3,
                    scale=8,
                    placeholder="Ask a question about your documents...",
                    label="Your Question"
                )

            with gr.Row():
                text_submit_btn = gr.Button(
                    "Ask Question",
                    elem_classes="tall-button",
                    variant="primary"
                )
                technique_dropdown = gr.Dropdown(
                    choices=rag_playground.rag_techniques,
                    value="Standard (Naive) RAG",
                    label="RAG Technique",
                    scale=2
                )
                dataset_dropdown = gr.Dropdown(
                    choices=["tech_docs", "faq_data", "news_articles", "user_pdfs"],
                    value="tech_docs",
                    label="Dataset",
                    scale=1
                )
                clear_button = gr.ClearButton(
                    [input_txt, chatbot],
                    elem_classes="tall-button",
                    value="Clear Chat"
                )

            # Function to process query and update logs
            def process_and_update_logs(history, message, technique, dataset, session_id):
                new_message, new_history = rag_playground.get_response(
                    history, message, technique, dataset, session_id)

                # Create simple text content for logs (no nested divs)
                if rag_playground.current_logs:
                    logs_text = "\n".join(rag_playground.current_logs)
                    log_html = f'<div class="logs-panel">{logs_text}</div>'
                else:
                    log_html = '<div class="logs-panel">No logs available</div>'

                return new_message, new_history, log_html

            # Function to clear everything
            def clear_session_and_logs(session_id):
                rag_playground.clear_conversation_history(session_id)
                return '<div class="logs-panel">Logs and conversation history cleared.</div>'

            # Event handlers
            text_submit_btn.click(
                process_and_update_logs,
                inputs=[chatbot, input_txt, technique_dropdown,
                        dataset_dropdown, session_id],
                outputs=[input_txt, chatbot, logs_output],
                queue=False
            )

            input_txt.submit(
                process_and_update_logs,
                inputs=[chatbot, input_txt, technique_dropdown,
                        dataset_dropdown, session_id],
                outputs=[input_txt, chatbot, logs_output],
                queue=False
            )

            clear_button.click(
                clear_session_and_logs,
                inputs=[session_id],
                outputs=logs_output
            )

        # PDF Upload Tab
        with gr.TabItem("📤 Upload PDFs"):
            gr.Markdown("""
            # Upload PDF Documents
            Upload PDF files to create your own searchable knowledge base.
            Your PDFs will be processed, chunked, and stored in ChromaDB for RAG querying.
            """)
            
            with gr.Row():
                with gr.Column(scale=2):
                    pdf_files = gr.File(
                        label="Select PDF Files",
                        file_count="multiple",
                        file_types=[".pdf"],
                        height=200
                    )
                    
                    collection_name = gr.Textbox(
                        value="user_pdfs",
                        label="Collection Name",
                        info="Name to store these PDFs under in ChromaDB"
                    )
                    
                    with gr.Row():
                        chunk_size = gr.Slider(
                            minimum=500,
                            maximum=2000,
                            value=1000,
                            step=100,
                            label="Chunk Size (characters)",
                            info="Larger chunks = more context, fewer pieces"
                        )
                        
                        chunk_overlap = gr.Slider(
                            minimum=0,
                            maximum=500,
                            value=200,
                            step=50,
                            label="Chunk Overlap (characters)",
                            info="Overlap between chunks to preserve context"
                        )
                    
                    process_btn = gr.Button(
                        "🚀 Process PDFs",
                        variant="primary",
                        size="lg"
                    )
                
                with gr.Column(scale=1):
                    status_output = gr.Textbox(
                        label="Status",
                        lines=15,
                        interactive=False
                    )
                    
                    info_output = gr.Markdown("")
            
            # Processing function
            def process_pdfs(files, coll_name, chunk_sz, overlap):
                if not files:
                    return "❌ No files selected", "Please select at least one PDF file."
                
                status_lines = []
                status_lines.append(f"Starting PDF processing...")
                status_lines.append(f"Collection: {coll_name}")
                status_lines.append(f"Files to process: {len(files)}\n")
                
                processor = PDFProcessor(collection_name=coll_name)
                
                total_chunks = 0
                successful_files = 0
                
                for idx, file in enumerate(files, 1):
                    try:
                        file_path = file.name if hasattr(file, 'name') else str(file)
                        status_lines.append(f"[{idx}/{len(files)}] Processing: {Path(file_path).name}")
                        
                        num_chunks, logs = processor.process_pdf_file(
                            file_path,
                            chunk_size=int(chunk_sz),
                            overlap=int(overlap)
                        )
                        
                        if num_chunks > 0:
                            successful_files += 1
                            total_chunks += num_chunks
                            status_lines.append(f"  ✓ Created {num_chunks} chunks")
                        else:
                            status_lines.append(f"  ⚠️ No content extracted")
                            
                    except Exception as e:
                        status_lines.append(f"  ❌ Error: {str(e)}")
                    
                    status_lines.append("")  # Blank line
                
                # Final summary
                status_lines.append("="*50)
                status_lines.append(f"Processing Complete!")
                status_lines.append(f"Files processed: {successful_files}/{len(files)}")
                status_lines.append(f"Total chunks created: {total_chunks}")
                status_lines.append("="*50)
                
                status_text = "\n".join(status_lines)
                
                if successful_files > 0:
                    info_md = f"""
### ✅ Success!

**{successful_files}** PDF(s) processed successfully.

**Total chunks created:** {total_chunks}

**Collection:** `{coll_name}`

You can now query these documents in the **RAG Playground** tab by selecting the `{coll_name}` dataset.
                    """
                else:
                    info_md = f"""
### ⚠️ No Files Processed

No PDFs were successfully processed. Please check:
- Files are valid PDFs
- PDFs contain extractable text (not just images)
- Error messages above for details
                    """
                
                return status_text, info_md
            
            process_btn.click(
                process_pdfs,
                inputs=[pdf_files, collection_name, chunk_size, chunk_overlap],
                outputs=[status_output, info_output]
            )

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7861,
        share=False,
        inbrowser=True,
        show_error=True
    )
