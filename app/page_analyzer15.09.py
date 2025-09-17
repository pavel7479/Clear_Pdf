import pprint
import torch
import pynvml
from transformers import AutoModel, AutoTokenizer
from PIL import Image
import logging

logger = logging.getLogger(__name__)

class PageAnalyzer:
    """Класс для оценки страниц PDF с помощью MiniCPM с учетом предыдущей страницы."""

    def __init__(self, processor, device=None):
        self.processor = processor
        self.previous_page_type = "ignore"

        # Инициализация модели и токенизатора
        self.model = AutoModel.from_pretrained(
            'openbmb/MiniCPM-V-4_5',
            trust_remote_code=True,
            attn_implementation='sdpa',
            torch_dtype=torch.bfloat16
        ).eval()

        self.tokenizer = AutoTokenizer.from_pretrained(
            'openbmb/MiniCPM-V-4_5',
            trust_remote_code=True
        )

        # Устройство
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            self.model = self.model.to(self.device)
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            gpu_name = pynvml.nvmlDeviceGetName(handle)
            memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            logger.info(
                f"Using GPU: {gpu_name}, total {memory_info.total / 1024**2:.2f} MB, free {memory_info.free / 1024**2:.2f} MB"
            )

        # Шаблон промта без подстановки previous_page_type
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

    def apply_rules(self, page_type: str) -> str:
        """
        Применяет логические правила к результату классификации модели.
        Корректирует результат с учётом предыдущей страницы.
        """
        corrected_type = page_type

        # Если модель сказала "specification", но предыдущая была "ignore" → запрещаем
        if self.previous_page_type == "ignore" and page_type == "specification":
            corrected_type = "ignore"

        # Здесь можно добавить новые правила в будущем
        # например: если подряд несколько drawings, то идущий после них specification разрешён и т.д.

        return corrected_type
    
    def classify_page(self, page_num: int) -> str:
        """Классификация страницы как drawing, specification или ignore с учетом предыдущей страницы."""
        try:
            page = self.processor.doc[page_num]
            text = page.get_text()
            images = page.get_images(full=True)
            drawings = page.get_drawings()
            text_len = len(text.strip())
            num_images = len(images)
            num_drawings = len(drawings)
            has_drawings = self.processor.has_drawings(page_num)

            # Логируем признаки страницы
            logger.info(
                f"Page {page_num} features:\n"
                f" 1) text_len = {text_len}\n"
                f" 2) num_images = {num_images}\n"
                f" 3) num_drawings = {num_drawings}\n"
                f" 4) has_drawings = {has_drawings}"
            )

            # Проверка на пустую страницу
            if text_len == 0 and num_images == 0 and num_drawings == 0:
                logger.warning(f"Page {page_num} appears empty -> classify as ignore")
                self.previous_page_type = "ignore"
                return "ignore"

            # Подставляем актуальный previous_page_type
            prompt = self.prompt_template.format(previous_page_type=self.previous_page_type)

            # Вывод промта только в терминал
            import pprint
            pprint.pprint([{"role": "user", "content": prompt + "\nClassify this page."}])

            # Вызов модели
            response = self.model.chat(image=self.processor.render_page_to_image(page_num),
                                    msgs=[{"role": "user", "content": prompt + "\nClassify this page."}],
                                    tokenizer=self.tokenizer,
                                    temperature=0.1)
            page_type = response.strip().lower()
            if page_type not in ["drawing", "specification", "ignore"]:
                page_type = "ignore"

            # Применяем пост-обработку правилами
            final_page_type = self.apply_rules(page_type)

            logger.info(f"Page {page_num}: raw_model = {page_type}, after_rules = {final_page_type}")

            # Обновляем состояние
            self.previous_page_type = final_page_type
            return final_page_type

        except Exception as e:
            logger.error(f"Page {page_num}: MiniCPM error: {e}", exc_info=True)
            return "ignore"

    def is_relevant_page(self, page_num: int) -> bool:
        """Возвращает True, если страница — чертёж или спецификация."""
        page_type = self.classify_page(page_num)
        return page_type in ["drawing", "specification"]
    



