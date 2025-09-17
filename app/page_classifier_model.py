import torch
import logging
from transformers import AutoModel, AutoTokenizer
from reference_loader import ReferenceLoader
from PIL import Image
import torchvision.transforms as T
import torch.nn.functional as F

logger = logging.getLogger(__name__)

class PageClassifierModel:
    """Wraps MiniCPM model for page classification, supports reference pages with similarity check."""

    def __init__(self, reference_pages=None, device=None):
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

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            self.model = self.model.to(self.device)

        # Загружаем reference pages, если указан путь
        self.reference_pages = ReferenceLoader(reference_pages).load_references() if reference_pages else {}
        logger.info(f"Loaded reference pages: "
                    f"drawing={len(self.reference_pages.get('drawing', []))}, "
                    f"specification={len(self.reference_pages.get('specification', []))}, "
                    f"ignore={len(self.reference_pages.get('ignore', []))}")

        # Простая трансформация для эмбеддингов
        self.transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
        ])

    def _compute_embedding(self, image: Image.Image) -> torch.Tensor:
        """Вычисляем эмбеддинг страницы через MiniCPM (через модельные представления)."""
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            embedding = self.model.get_image_features(img_tensor)  # условный метод
        return F.normalize(embedding, dim=-1)

    def _most_similar_reference(self, image: Image.Image) -> str:
        """Находим наиболее похожий эталон и возвращаем его тип."""

        if not self.reference_pages:
            return None

        emb = self._compute_embedding(image)
        best_type = None
        best_score = -1

        for page_type, images in self.reference_pages.items():
            for ref_image in images:
                ref_emb = self._compute_embedding(ref_image)
                sim = (emb @ ref_emb.T).item()  # косинусная похожесть
                if sim > best_score:
                    best_score = sim
                    best_type = page_type

        return best_type if best_score > 0.8 else None  # порог можно подбирать

    def classify(self, image: Image.Image, prompt: str, temperature: float = 0.1) -> str:
        """Returns page type, using MiniCPM and optional reference page similarity."""
        try:
            # Сначала стандартная классификация
            msgs = [{"role": "user", "content": prompt + "\nClassify this page."}]
            response = self.model.chat(image=image, msgs=msgs, tokenizer=self.tokenizer, temperature=temperature)
            page_type = response.strip().lower()
            if page_type not in ["drawing", "specification", "ignore"]:
                page_type = "ignore"

            logger.info(f"Raw model prediction: {page_type}")

            # Проверяем эталонные страницы
            ref_type = self._most_similar_reference(image)

            if ref_type:
                logger.info(f"Reference page suggests type: {ref_type}")
                page_type = ref_type  # корректируем по эталону

            return page_type

        except Exception as e:
            logger.error(f"Model classification error: {e}", exc_info=True)
            return "ignore"


