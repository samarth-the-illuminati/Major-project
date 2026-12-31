from pathlib import Path


def load_text_from_file(input_path: str) -> str:
    """
    Loads plain text from a .txt file, or extracts text from a .pdf
    using PyMuPDF if the extension is .pdf.
    """

    path = Path(input_path)

    if path.suffix.lower() == ".pdf":
        import fitz  # PyMuPDF

        document = fitz.open(path)

        pages_text = [page.get_text() for page in document]

        document.close()

        return "\n".join(pages_text)

    return path.read_text(encoding="utf-8", errors="ignore")
