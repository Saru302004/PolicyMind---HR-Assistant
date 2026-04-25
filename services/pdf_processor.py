"""Document loading and text preprocessing for HR policy files."""

from dataclasses import dataclass
from pathlib import Path
import re

from docx import Document as DocxDocument
from pypdf import PdfReader

from utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class DocumentPage:
    """A single page or logical section from a source document."""

    text: str
    file_name: str
    page_number: int | None
    source_path: str


class PDFProcessor:
    """Load and clean PDF policy documents, with DOCX support as a practical extension."""

    supported_suffixes = {".pdf", ".docx"}

    def load_documents(self, folder_path: Path) -> list[DocumentPage]:
        """Load all supported documents from a folder."""

        folder = Path(folder_path)
        if not folder.exists():
            raise FileNotFoundError(f"Document folder not found: {folder}")

        pages: list[DocumentPage] = []
        for file_path in sorted(folder.iterdir()):
            if file_path.suffix.lower() not in self.supported_suffixes:
                continue
            try:
                pages.extend(self._load_file(file_path))
            except Exception:
                logger.exception("Failed to process document=%s", file_path)
        return pages

    def _load_file(self, file_path: Path) -> list[DocumentPage]:
        """Load one document based on file suffix."""

        if file_path.suffix.lower() == ".pdf":
            return self._load_pdf(file_path)
        return self._load_docx(file_path)

    def _load_pdf(self, file_path: Path) -> list[DocumentPage]:
        """Extract text from each page of a PDF file."""

        reader = PdfReader(str(file_path))
        pages: list[DocumentPage] = []
        for index, page in enumerate(reader.pages, start=1):
            text = self.clean_text(page.extract_text() or "")
            if text:
                pages.append(
                    DocumentPage(
                        text=text,
                        file_name=file_path.name,
                        page_number=index,
                        source_path=str(file_path),
                    )
                )
        return pages

    def _load_docx(self, file_path: Path) -> list[DocumentPage]:
        """Extract text from a DOCX file as one logical page."""

        document = DocxDocument(str(file_path))
        paragraphs = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
        text = self.clean_text("\n".join(paragraphs))
        if not text:
            return []
        return [DocumentPage(text=text, file_name=file_path.name, page_number=None, source_path=str(file_path))]

    @staticmethod
    def clean_text(text: str) -> str:
        """Normalize whitespace while preserving sentence boundaries."""

        text = text.replace("\x00", " ")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
        return text.strip()
