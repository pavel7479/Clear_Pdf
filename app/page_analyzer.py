import logging

import torch
from page_features_extractor import PageFeaturesExtractor
from page_classifier_model import PageClassifierModel
from post_processor_rules import PostProcessorRules

logger = logging.getLogger(__name__)

class PageAnalyzer:
    """OOП “дирижер”: связывает признаки, модель и пост-обработку."""

    def __init__(self, processor, reference_pages=None, device=None):
        self.processor = processor
        self.previous_page_type = "ignore"
        self.features_extractor = PageFeaturesExtractor(processor)
        self.model = PageClassifierModel(reference_pages=reference_pages, device=device)
        self.rules = PostProcessorRules()

        self.prompt_template = """
You are a PDF page classifier for technical catalogs of machines (tractors, cranes, loaders).

Classify each page strictly as one of:
- drawing: Technical drawings, exploded views, diagrams with arrows, callouts, or part breakdowns.
- specification: Tables listing spare parts with columns POS, ITEM, CODE, DESCRIPTION, QTY, REMARK. Must contain numeric POS/QTY entries.
- ignore: All other pages (titles, preface, table of contents, logos, decorative images, etc.).

Rules:
- A specification page can only appear immediately after a drawing page.
- If the previous page was ignore, this page cannot be specification.
- Do NOT classify as specification if it is only a table of contents or section list.
- Do NOT classify as drawing if the page only has logos, icons, or simple illustrations.

Previous page type: {previous_page_type}

Return only one word: drawing, specification, or ignore.
"""

    def classify_page(self, page_num: int) -> str:
        features = self.features_extractor.extract(page_num)

        logger.info(f"Page {page_num} features: {features}")
        
        if features["text_len"] == 0 and features["num_images"] == 0 and features["num_drawings"] == 0:
            logger.warning(f"Page {page_num} appears empty -> classify as ignore")
            self.previous_page_type = "ignore"
            return "ignore"

        prompt = self.prompt_template.format(previous_page_type=self.previous_page_type)
        image = self.processor.render_page_to_image(page_num)

        # ==== Проверка эталонных страниц ====
        ref_type = self.model._most_similar_reference(image)
        if ref_type:
            raw_type = ref_type
            logger.info(f"Page {page_num}: classified by reference as {ref_type}")
        else:
            # Если эталон не подошёл — вызываем MiniCPM
            raw_type = self.model.classify(image=image, prompt=prompt, temperature=0.1)
            # освобождаем GPU память сразу после классификации
            torch.cuda.empty_cache()
        # ====================================

        # Применяем правила с учётом фичей и предыдущего типа
        final_type = self.rules.apply(raw_type, features, self.previous_page_type)

        logger.info(
            f"Page {page_num}: raw_model={raw_type}, after_rules={final_type}, features={features}"
        )
        self.previous_page_type = final_type
        return final_type

    def is_relevant_page(self, page_num: int) -> bool:
        """Returns True if page is drawing or specification"""
        page_type = self.classify_page(page_num)
        return page_type in ["drawing", "specification"]
