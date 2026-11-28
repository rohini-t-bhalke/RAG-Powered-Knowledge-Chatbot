"""Load PDF, DOCX, PPTX, TXT, CSV and Excel files into LangChain Documents."""
import csv
import os
from io import BytesIO, StringIO
from typing import List, Union
from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document
from utils import PDFProcessingError, get_logger

logger = get_logger("document_loader")
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".txt", ".csv", ".xlsx", ".xlsm"}


def _read_bytes(file_obj: Union[str, object]) -> bytes:
    if isinstance(file_obj, str):
        if not os.path.exists(file_obj):
            raise PDFProcessingError(f"File not found: '{file_obj}'")
        with open(file_obj, "rb") as f:
            return f.read()
    if hasattr(file_obj, "getvalue"):
        return file_obj.getvalue()
    if hasattr(file_obj, "read"):
        try:
            file_obj.seek(0)
        except Exception:
            pass
        data = file_obj.read()
        try:
            file_obj.seek(0)
        except Exception:
            pass
        return data.encode("utf-8") if isinstance(data, str) else data
    raise PDFProcessingError("Unsupported file input type.")


def _text_document(text: str, filename: str, **metadata) -> List[Document]:
    text = (text or "").strip()
    if not text:
        raise PDFProcessingError(f"'{filename}' contains no extractable text.")
    return [Document(page_content=text, metadata={"source": filename, **metadata})]


def load_document(file_obj, filename: str = None) -> List[Document]:
    if filename is None:
        filename = file_obj if isinstance(file_obj, str) else getattr(file_obj, "name", "uploaded_file")
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise PDFProcessingError(f"'{filename}' has an unsupported file type. Supported: PDF, DOCX, PPTX, TXT, CSV, XLSX.")
    raw = _read_bytes(file_obj)
    docs: List[Document] = []
    try:
        if ext == ".pdf":
            reader = PdfReader(BytesIO(raw))
            for page_number, page in enumerate(reader.pages):
                text = (page.extract_text() or "").strip()
                if text:
                    docs.append(Document(page_content=text, metadata={"source": filename, "page": page_number, "file_type": "pdf"}))
            if not docs:
                raise PDFProcessingError(f"'{filename}' contains no extractable text. Scanned PDFs need OCR, which is not included yet.")
        elif ext == ".docx":
            from docx import Document as DocxDocument
            document = DocxDocument(BytesIO(raw))
            text = "\n".join(p.text for p in document.paragraphs if p.text.strip())
            for table in document.tables:
                for row in table.rows:
                    text += "\n" + " | ".join(cell.text.strip() for cell in row.cells)
            docs = _text_document(text, filename, file_type="docx")
        elif ext == ".pptx":
            from pptx import Presentation
            presentation = Presentation(BytesIO(raw))
            for slide_no, slide in enumerate(presentation.slides, start=1):
                bits = [shape.text for shape in slide.shapes if getattr(shape, "has_text_frame", False) and shape.text.strip()]
                if bits:
                    docs.append(Document(page_content="\n".join(bits), metadata={"source": filename, "page": slide_no - 1, "slide": slide_no, "file_type": "pptx"}))
            if not docs:
                raise PDFProcessingError(f"'{filename}' contains no extractable slide text.")
        elif ext == ".txt":
            docs = _text_document(raw.decode("utf-8-sig", errors="replace"), filename, file_type="txt")
        elif ext == ".csv":
            content = raw.decode("utf-8-sig", errors="replace")
            rows = list(csv.reader(StringIO(content)))
            text = "\n".join(" | ".join(cell.strip() for cell in row) for row in rows)
            docs = _text_document(text, filename, file_type="csv")
        elif ext in {".xlsx", ".xlsm"}:
            from openpyxl import load_workbook
            workbook = load_workbook(BytesIO(raw), read_only=True, data_only=True)
            for sheet in workbook.worksheets:
                rows = []
                for row in sheet.iter_rows(values_only=True):
                    values = [str(value) for value in row if value is not None]
                    if values:
                        rows.append(" | ".join(values))
                if rows:
                    docs.append(Document(page_content="\n".join(rows), metadata={"source": filename, "sheet": sheet.title, "file_type": ext.lstrip(".")}))
            if not docs:
                raise PDFProcessingError(f"'{filename}' contains no readable cell data.")
    except PDFProcessingError:
        raise
    except Exception as exc:
        raise PDFProcessingError(f"Could not process '{filename}': {exc}") from exc
    logger.info("Loaded %d text section(s) from '%s'", len(docs), filename)
    return docs


def load_documents(files, filenames: List[str] = None) -> List[Document]:
    if not files:
        raise PDFProcessingError("No files were provided.")
    if filenames is None:
        filenames = [f if isinstance(f, str) else getattr(f, "name", "uploaded_file") for f in files]
    all_documents: List[Document] = []
    errors = []
    for file_obj, filename in zip(files, filenames):
        try:
            all_documents.extend(load_document(file_obj, filename))
        except PDFProcessingError as exc:
            logger.error("%s", exc)
            errors.append(str(exc))
    if not all_documents:
        raise PDFProcessingError("None of the uploaded files could be processed:\n" + "\n".join(errors))
    if errors:
        logger.warning("Skipped %d file(s): %s", len(errors), errors)
    return all_documents


# Backward-compatible aliases used by the original project.
def load_pdf(file_obj, filename: str = None) -> List[Document]:
    if filename is None:
        filename = file_obj if isinstance(file_obj, str) else getattr(file_obj, "name", "uploaded.pdf")
    if Path(filename).suffix.lower() != ".pdf":
        raise PDFProcessingError(f"'{filename}' is not a PDF file.")
    return load_document(file_obj, filename)


def load_pdfs(files, filenames: List[str] = None) -> List[Document]:
    return load_documents(files, filenames)
