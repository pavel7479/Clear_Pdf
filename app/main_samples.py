import os
from PIL import Image
import fitz  # PyMuPDF
import logging

from pdf_processor import PdfProcessor
from page_analyzer import PageAnalyzer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_reference_pages(folder_path):
    """
    Загружает эталонные страницы из папки reference_samples.
    Ожидаются файлы: drawing1.pdf, specification1.pdf, ignore1.pdf и т.п.
    Возвращает словарь: {"drawing": [Image, ...], ...}
    """
    reference_pages = {"drawing": [], "specification": [], "ignore": []}
    for filename in os.listdir(folder_path):
        if not filename.lower().endswith(".pdf"):
            continue
        page_type = None
        for key in reference_pages.keys():
            if filename.lower().startswith(key):
                page_type = key
                break
        if page_type:
            pdf_path = os.path.join(folder_path, filename)
            doc = fitz.open(pdf_path)
            pix = doc[0].get_pixmap()
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            reference_pages[page_type].append(img)
    return reference_pages

def main(input_pdf: str, output_folder: str = "output"):
    processor = PdfProcessor(input_pdf)
    analyzer = PageAnalyzer(processor)

    # Создаём папку для результата, если её нет
    os.makedirs(output_folder, exist_ok=True)

    output_doc = fitz.open()

    for page_num in range(len(processor.doc)):
        page_image = processor.render_page_to_image(page_num)
        page_type = analyzer.classify_page(page_num)

        # Проверка эталонных страниц
        ref_type = analyzer.model._most_similar_reference(page_image)
        if ref_type:
            logger.info(f"Page {page_num}: classification corrected by reference page -> {ref_type}")

        logger.info(f"Page {page_num}: final type = {page_type}")

        if page_type in ["drawing", "specification"]:
            output_doc.insert_pdf(processor.doc, from_page=page_num, to_page=page_num)

    # Формируем путь для нового PDF
    base_name = os.path.splitext(os.path.basename(input_pdf))[0]
    output_path = os.path.join(output_folder, f"{base_name}_cleaned.pdf")
    output_doc.save(output_path)
    output_doc.close()

    logger.info(f"Cleaned PDF saved to {output_path}")


if __name__ == "__main__":
    input_pdf_path = "/root/Clear_Pdf/pdf_files/для тестирования cleaner/43_Shanmon Backhoe Loader 388T Exploded Drawing Parts Сatalog 2024.03.01 (1)-1-50.pdf"
    output_folder_path = "/root/Clear_Pdf/pdf_files/clear/02"
    main(input_pdf_path, output_folder_path)
