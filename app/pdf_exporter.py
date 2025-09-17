# File: pdf_exporter.py
import fitz
import os
import logging
from typing import List
from pdf_processor import PdfProcessor

logger = logging.getLogger(__name__)

class PdfExporter:
    """Exports selected pages to a new PDF file."""
    
    def __init__(self, pdf_path: str, output_dir: str = './cleaned_output'):
        self.pdf_path = pdf_path
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.doc = fitz.open(pdf_path)

    def export_pages(self, clean_pages: List[int], output_filename: str = None) -> str:
        if not clean_pages:
            logger.warning("No clean pages to export.")
            return ""

        new_doc = fitz.open()
        for page_num in sorted(clean_pages):
            new_doc.insert_pdf(self.doc, from_page=page_num, to_page=page_num)

        if not output_filename:
            base_name = os.path.basename(self.pdf_path)
            output_filename = f"cleaned_{base_name}"

        output_path = os.path.join(self.output_dir, output_filename)
        new_doc.save(output_path)
        new_doc.close()
        logger.info(f"Cleaned PDF saved: {output_path} with {len(clean_pages)} pages")
        return output_path

    def close(self):
        if self.doc:
            self.doc.close()