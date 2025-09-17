import os
import logging
from tqdm import tqdm
from pdf_cleaner import PdfCleaner

# Настройка логов
logging.basicConfig(
    level=logging.INFO,
    filename="app.log",        # имя файла логов
    filemode="a",              # "a" = дозапись, "w" = перезаписывать при каждом запуске
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)
logger = logging.getLogger(__name__)

def main():
    input_path = "/root/Clear_Pdf/pdf_files/для тестирования cleaner/49_RT100 Rough Terrain Crane Spare parts catalog-200-250.pdf"
    output_dir = "/root/Clear_Pdf/pdf_files/clear"

    cleaner = PdfCleaner(input_path, output_dir, dpi=600)

    total_pages = len(cleaner.processor.doc)
    with tqdm(total=total_pages, desc="Processing PDF pages") as pbar:
        clean_pages, output_path = cleaner.clean_pdf(progress_bar=pbar, return_pages=True)

    # Выводим классификацию по каждой странице
    print("\n=== Classification results ===")
    for page_num, label in clean_pages.items():
        print(f"Page {page_num + 1}: {label}")

    logger.info(f"PDF cleaned. Saved to {output_path}")

if __name__ == "__main__":
    main()
