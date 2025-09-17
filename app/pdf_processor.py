import fitz
import logging
from PIL import Image

logger = logging.getLogger(__name__)

class PdfProcessor:
    """Handles low-level PDF operations: text, images, and drawings detection."""
    
    def __init__(self, pdf_path: str, dpi: int = 600):
        self.pdf_path = pdf_path
        self.doc = fitz.open(pdf_path)
        self.dpi = dpi
        logger.info(f"Initialized PdfProcessor for {pdf_path} with DPI={dpi}")

    def extract_text_from_page(self, page_num: int) -> str:
        return self.doc[page_num].get_text()

    def render_page_to_image(self, page_num: int) -> Image.Image:
        pix = self.doc[page_num].get_pixmap(matrix=fitz.Matrix(self.dpi / 72, self.dpi / 72), clip=self.doc[page_num].rect)
        return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    def has_drawings(self, page_num: int) -> bool:
        page = self.doc[page_num]
        drawings = page.get_drawings()
        images = page.get_images(full=True)
        text_len = len(page.get_text().strip())
        
        if len(drawings) > 50:
            logger.debug(f"Page {page_num}: Detected {len(drawings)} vector drawings")
            return True
        if len(images) > 0:
            logger.debug(f"Page {page_num}: Detected {len(images)} images")
            return True
        if not text_len and (drawings or images):
            logger.debug(f"Page {page_num}: No text but graphics present")
            return True
        return False

    def close(self):
        self.doc.close()