# app.py
import os
import io
import json
import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from PIL import Image
import fitz  # PyMuPDF
import requests

# Optional local OCR
try:
    import pytesseract
    HAS_PYTESSERACT = True
except Exception:
    HAS_PYTESSERACT = False

from google import genai

# Load environment variables
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("MODEL", "gemini-2.5-flash")
OCR_SPACE_API_KEY = os.getenv("OCR_SPACE_API_KEY", "helloworld")  # 'helloworld' is OCR.space demo key
MAX_OCR_PAGES_DEFAULT = int(os.getenv("MAX_OCR_PAGES", "0"))  # 0 = all

if not GEMINI_API_KEY:
    st.error("Please set your GEMINI_API_KEY in the .env file.")
    st.stop()

os.environ["GEMINI_API_KEY"] = GEMINI_API_KEY
client = genai.Client()

# ---------- Helper functions ----------

def _ocr_with_pytesseract_image(img: Image.Image) -> str:
    try:
        return pytesseract.image_to_string(img)
    except Exception:
        return ""

def _ocr_with_ocr_space_file_bytes(file_bytes: bytes, language: str = "eng"):
    """
    Send the PDF file bytes directly to OCR.space (they support PDFs).
    Returns extracted text or empty string on failure.
    """
    url = "https://api.ocr.space/parse/image"
    files = {"file": ("file.pdf", file_bytes)}
    data = {
        "apikey": OCR_SPACE_API_KEY,
        "language": language,
        "isOverlayRequired": False,
        "OCREngine": 2  # newer engine
    }
    try:
        r = requests.post(url, files=files, data=data, timeout=120)
        r.raise_for_status()
        result = r.json()
        parsed_text = []
        if result.get("IsErroredOnProcessing"):
            # include message for debugging
            st.warning(f"OCR.space reported error: {result.get('ErrorMessage')}")
            return ""
        for parsed in result.get("ParsedResults", []):
            text = parsed.get("ParsedText", "")
            if text:
                parsed_text.append(text)
        return "\n\n".join(parsed_text).strip()
    except Exception as e:
        st.warning(f"OCR.space request failed: {e}")
        return ""

def extract_text_from_pdf(file, max_ocr_pages=None):
    """
    1) Try selectable text via PyPDF2.
    2) If empty, render pages with PyMuPDF and OCR each page:
       - try pytesseract (local) if available
       - else fall back to OCR.space API (sends PDF bytes to OCR.space)
    """
    # ensure file pointer at start
    try:
        file.seek(0)
    except Exception:
        pass

    # 1) Try selectable text
    try:
        reader = PdfReader(file)
        text_parts = []
        for page in reader.pages:
            try:
                text_parts.append(page.extract_text() or "")
            except Exception:
                text_parts.append("")
        combined_text = "\n\n".join(text_parts).strip()
        if combined_text:
            st.info("Selectable text found — using it (no OCR needed).")
            return combined_text
    except Exception:
        combined_text = ""

    # 2) No selectable text -> OCR required
    st.info("No selectable text found — rendering pages and attempting OCR...")

    # try OCR.space by sending original PDF bytes (fastest network fallback)
    # Only attempt OCR.space first if pytesseract is not present,
    # because OCR.space can accept the full PDF and extract all pages server-side.
    try:
        file.seek(0)
        file_bytes = file.read()
    except Exception as e:
        st.error(f"Failed to read file bytes for OCR: {e}")
        return ""

    # If local pytesseract is NOT available, try OCR.space (server-side PDF OCR)
    if not HAS_PYTESSERACT:
        st.info("Local Tesseract not available — trying OCR.space web API (no local binaries).")
        ocr_text = _ocr_with_ocr_space_file_bytes(file_bytes)
        if ocr_text:
            st.success("✅ OCR completed via OCR.space")
            return ocr_text
        else:
            st.warning("OCR.space failed or returned no text. Falling back to page-by-page rendering + OCR attempts.")

    # If we reach here, either pytesseract exists or OCR.space failed.
    # Render pages with PyMuPDF and OCR page-by-page:
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as e:
        st.error(f"Failed to open PDF with PyMuPDF: {e}")
        return ""

    total_pages = doc.page_count
    if max_ocr_pages and max_ocr_pages > 0:
        pages_to_process = range(min(max_ocr_pages, total_pages))
    else:
        pages_to_process = range(total_pages)

    page_texts = []
    progress = st.progress(0)
    for idx, pno in enumerate(pages_to_process, start=1):
        try:
            page = doc.load_page(pno)
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # adjust zoom if needed
            img = Image.open(io.BytesIO(pix.tobytes("png")))
        except Exception as e:
            st.warning(f"Failed to render page {pno}: {e}")
            continue

        # Try pytesseract if available
        if HAS_PYTESSERACT:
            txt = _ocr_with_pytesseract_image(img)
            if txt and txt.strip():
                page_texts.append(txt)
            else:
                # if pytesseract produced nothing on this page, try OCR.space on that single page image
                buffered = io.BytesIO()
                img.save(buffered, format="PNG")
                page_bytes = buffered.getvalue()
                st.info(f"Local OCR returned nothing on page {pno}. Trying OCR.space for page {pno}...")
                txt2 = _ocr_with_ocr_space_file_bytes(page_bytes)
                if txt2:
                    page_texts.append(txt2)
        else:
            # No local tesseract: use OCR.space for this page image (safe fallback)
            buffered = io.BytesIO()
            img.save(buffered, format="PNG")
            page_bytes = buffered.getvalue()
            st.info(f"Using OCR.space for page {pno}...")
            txt = _ocr_with_ocr_space_file_bytes(page_bytes)
            if txt:
                page_texts.append(txt)

        progress.progress(idx / len(pages_to_process))

    progress.empty()
    combined = "\n\n".join(page_texts).strip()
    if combined:
        st.success("✅ OCR extraction complete (page-by-page).")
    else:
        st.error("❌ OCR finished but no readable text was found.")
    return combined

# ---------- summarization helpers ----------

def chunk_text(text, chunk_size=2500):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        # try to break at sentence boundary
        if end < len(text):
            lookahead = text[end:end+200]
            for sep in ("\n\n", "\n", ". "):
                i = lookahead.find(sep)
                if i != -1:
                    end = end + i + len(sep)
                    break
        chunks.append(text[start:end].strip())
        start = end
    return [c for c in chunks if c]

def summarize_text_with_gemini(text):
    chunks = chunk_text(text)
    if len(chunks) > 12:
        chunks = chunks[:12]  # cap to avoid high cost
    summaries = []
    for i, chunk in enumerate(chunks, start=1):
        with st.spinner(f"Summarizing chunk {i}/{len(chunks)}..."):
            prompt = "Summarize the following excerpt into 3-6 sentences, keep important facts:\n\n" + chunk
            resp = client.models.generate_content(model=MODEL, contents=prompt)
            summaries.append(resp.text.strip())
    # combine
    combined_prompt = "Combine these short summaries into a single 3-6 sentence summary:\n\n" + "\n\n".join(summaries)
    final = client.models.generate_content(model=MODEL, contents=combined_prompt)
    return final.text.strip()

# ---------- Streamlit UI ----------

st.set_page_config(page_title="Smart Summarizer", page_icon="📄")
st.title("📄 Smart Summarizer")
st.caption("Uses PyMuPDF + local Tesseract (if available) or OCR.space API as fallback.")

uploaded_pdf = st.file_uploader("Upload a PDF file", type=["pdf"])
max_ocr_pages = st.number_input("Max OCR pages (0 = all)", min_value=0, max_value=1000, value=MAX_OCR_PAGES_DEFAULT)
max_ocr_pages = None if max_ocr_pages == 0 else int(max_ocr_pages)

if uploaded_pdf:
    with st.spinner("Extracting text (selectable text first, then OCR)..."):
        extracted = extract_text_from_pdf(uploaded_pdf, max_ocr_pages=max_ocr_pages)

    if not extracted or not extracted.strip():
        st.error("❌ No text could be extracted. Try enabling OCR_SPACE_API_KEY in .env or install Tesseract locally.")
    else:
        st.success("✅ Text extracted.")
        st.write(f"Extracted {len(extracted)} characters.")
        if st.button("Generate Summary"):
            with st.spinner("Summarizing with Gemini 2.5..."):
                summary = summarize_text_with_gemini(extracted)
            st.subheader("Summary")
            st.write(summary)
            st.download_button("Download summary", summary, "summary.txt")
else:
    st.info("Upload a PDF to start.")






