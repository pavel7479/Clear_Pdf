import logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class PostProcessorRules:
    MAX_DRAWINGS_THRESHOLD = 9800

    def __init__(self, reference_pages=None):
        self.reference_pages = reference_pages or {}

    def apply_sequence_rules(self, raw_type: str, previous_page_type: str) -> str:
        corrected_type = raw_type
        if previous_page_type == "ignore" and raw_type == "specification":
            corrected_type = "ignore"
        return corrected_type

    def apply_feature_rules(self, corrected_type: str, features: dict) -> str:
        if features.get("num_drawings", 0) > self.MAX_DRAWINGS_THRESHOLD:
            logger.info(f"Page has {features['num_drawings']} vector objects -> classify as ignore")
            corrected_type = "ignore"
        return corrected_type

    def apply(self, raw_type: str, features: dict, previous_page_type: str) -> str:
        corrected_type = self.apply_sequence_rules(raw_type, previous_page_type)
        corrected_type = self.apply_feature_rules(corrected_type, features)
        return corrected_type

