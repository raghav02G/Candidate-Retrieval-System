import os
import logging
import tempfile
import subprocess
from pathlib import Path
from typing import Optional, Tuple
import PyPDF2
import pdfplumber
import pytesseract
from pdf2image import convert_from_path
from docx import Document
import docx2txt
from PIL import Image
from typing import Any

logger = logging.getLogger(__name__)

class ImprovedTextExtractor:
    """Enhanced text extraction with multiple fallback methods"""

    def __init__(self):
        self.supported_formats = {".pdf", ".docx", ".doc", ".txt"}

    def extract_text(self, file_path: str) -> Tuple[Optional[str], dict]:
        ext = Path(file_path).suffix.lower()
        metadata: dict[str, Any] = {"file_path": file_path, "status": "success"}

        if ext not in self.supported_formats:
            metadata["status"] = "unsupported_format"
            return None, metadata

        try:
            if ext == ".pdf":
                text, method = self._extract_pdf(file_path)
            elif ext in {".docx", ".doc"}:
                text, method = self._extract_docx(file_path)
            else:
                text, method = self._extract_txt(file_path)

            if not text or len(text.strip()) < 50:
                raise ValueError("Insufficient text extracted")

            metadata["method"] = method
            metadata["char_count"] = len(text)
            return text, metadata

        except Exception as e:
            logger.error(f"Extraction failed for {file_path}: {str(e)}")
            metadata.update({"status": "failed", "error": str(e)})
            return None, metadata

    def _extract_pdf(self, file_path: str) -> Tuple[str, str]:
        text = ""
        try:
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    text += page.extract_text() or ""
            if text.strip():
                return text, "pdfplumber"
        except Exception as e:
            logger.warning(f"pdfplumber failed: {e}")

        try:
            pdf_reader = PyPDF2.PdfReader(file_path)
            text = "".join(page.extract_text() or "" for page in pdf_reader.pages)
            if text.strip():
                return text, "pypdf2"
        except Exception as e:
            logger.warning(f"PyPDF2 failed: {e}")

        try:
            images = convert_from_path(file_path)
            text = "".join(pytesseract.image_to_string(img) for img in images)
            if text.strip():
                return text, "ocr"
        except Exception as e:
            logger.warning(f"OCR failed: {e}")

        raise ValueError("All PDF extraction methods failed")

    def _extract_docx(self, file_path: str) -> Tuple[str, str]:
        try:
            text = docx2txt.process(file_path)
            if text.strip():
                return text, "docx2txt"
        except Exception as e:
            logger.warning(f"docx2txt failed: {e}")

        try:
            doc = Document(file_path)
            text = "\n".join(p.text for p in doc.paragraphs)
            if text.strip():
                return text, "python-docx"
        except Exception as e:
            logger.warning(f"python-docx failed: {e}")

        raise ValueError("DOCX extraction failed")

    def _extract_txt(self, file_path: str) -> Tuple[str, str]:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read(), "plain-text"
        except Exception as e:
            logger.error(f"TXT extraction failed: {e}")
            raise
