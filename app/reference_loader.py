import os
from pathlib import Path
import fitz  # PyMuPDF
from PIL import Image

class ReferenceLoader:
    """Загружает эталонные страницы PDF из папки проекта и возвращает словарь с изображениями."""

    def __init__(self, folder_path: str):
        self.folder_path = Path(folder_path)
        if not self.folder_path.exists():
            raise ValueError(f"Folder {folder_path} does not exist")

    def load_references(self) -> dict:
        """
        Возвращает словарь:
        {
            "drawing": [Image, Image, ...],
            "specification": [Image, ...],
            "ignore": [Image, ...]
        }
        """
        reference_pages = {"drawing": [], "specification": [], "ignore": []}

        for file_path in self.folder_path.glob("*.pdf"):
            # Определяем тип по названию файла
            name_lower = file_path.stem.lower()
            if "drawing" in name_lower:
                key = "drawing"
            elif "specification" in name_lower:
                key = "specification"
            elif "ignor" in name_lower:
                key = "ignore"
            else:
                continue  # Файл не распознан

            # Загружаем первую страницу PDF как изображение
            doc = fitz.open(file_path)
            page = doc[0]
            pix = page.get_pixmap()
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            reference_pages[key].append(img)

        return reference_pages
