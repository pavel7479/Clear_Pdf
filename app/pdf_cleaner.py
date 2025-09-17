import os
import time
import uuid
import logging
from typing import List
import torch
import pynvml
from pdf_processor import PdfProcessor
from pdf_exporter import PdfExporter
from page_analyzer import PageAnalyzer

logger = logging.getLogger(__name__)

class PdfCleaner:
    """Очистка PDF: оставляет только страницы с чертежами и спецификациями через MiniCPM."""

    def __init__(self, pdf_path: str, output_dir: str = './cleaned_output', dpi: int = 600):
        self.session_id = str(uuid.uuid4())
        logger.info(f"Session {self.session_id}: Initializing PdfCleaner for {pdf_path}")

        # PDF процессор
        self.processor = PdfProcessor(pdf_path, dpi=dpi)

        # Analyzer с MiniCPM
        self.analyzer = PageAnalyzer(self.processor)

        # Экспортер
        self.exporter = PdfExporter(pdf_path, output_dir)

        # Логируем GPU
        if torch.cuda.is_available():
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            gpu_name = pynvml.nvmlDeviceGetName(handle)
            memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            logger.info(f"Session {self.session_id}: GPU Available - {gpu_name}, "
                        f"Total Memory: {memory_info.total / 1024**2:.2f} MB, "
                        f"Free: {memory_info.free / 1024**2:.2f} MB")

    def clean_pdf(self, progress_bar=None, return_pages=False):
        start_time = time.time()
        total_pages = len(self.processor.doc)
        logger.info(f"Session {self.session_id}: Starting PDF cleaning: {total_pages} pages")

        clean_pages: List[int] = []
        classification: dict[int, str] = {}

        # Основной цикл
        for page_num in range(total_pages):
            page_start = time.time()
            label = self.analyzer.classify_page(page_num)

            classification[page_num] = label

            if label in ("drawing", "specification"):
                clean_pages.append(page_num)

            logger.info(
                f"Session {self.session_id}: Page {page_num} classified as {label}, "
                f"processed in {time.time() - page_start:.2f}s"
            )

            if progress_bar:
                progress_bar.update(1)

        # Лог сводки
        logger.info(
            f"Session {self.session_id}: Found {len(clean_pages)} relevant pages: {clean_pages}, "
            f"total time: {time.time() - start_time:.2f}s"
        )

        # Экспорт
        output_path = self.exporter.export_pages(clean_pages)

        if return_pages:
            return classification, output_path
        return output_path

    def __del__(self):
        try:
            self.processor.close()
            if hasattr(self, 'exporter') and self.exporter:
                self.exporter.close()
        except Exception:
            pass
        logger.info(f"Session {getattr(self, 'session_id', 'unknown')}: PDF resources closed")
