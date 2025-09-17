import logging

logger = logging.getLogger(__name__)

class PageFeaturesExtractor:
    """Extracts features from a PDF page for classification."""

    def __init__(self, processor):
        self.processor = processor

    def extract(self, page_num: int) -> dict:
        page = self.processor.doc[page_num]
        text = page.get_text()
        images = page.get_images(full=True)
        drawings = page.get_drawings()
        text_len = len(text.strip())
        num_images = len(images)
        num_drawings = len(drawings)
        has_drawings = self.processor.has_drawings(page_num)

        features = {
            "text_len": text_len,
            "num_images": num_images,
            "num_drawings": num_drawings,
            "has_drawings": has_drawings
        }

        logger.info(f"Page {page_num} features: {features}")
        return features
