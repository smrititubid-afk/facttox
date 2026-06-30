
import trafilatura
import fitz
from PIL import Image
import pytesseract


def extract_text_from_url(url):
    try:
        downloaded = trafilatura.fetch_url(url)

        if downloaded is None:
            return {
                "success": False,
                "text": "",
                "message": "Could not download the URL content."
            }

        extracted_text = trafilatura.extract(downloaded)

        if extracted_text is None or len(extracted_text.strip()) == 0:
            return {
                "success": False,
                "text": "",
                "message": "Could not extract readable text from this URL."
            }

        return {
            "success": True,
            "text": extracted_text.strip(),
            "message": "URL text extracted successfully."
        }

    except Exception as e:
        return {
            "success": False,
            "text": "",
            "message": str(e)
        }


def extract_text_from_pdf(pdf_path):
    try:
        doc = fitz.open(pdf_path)
        all_text = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            page_text = page.get_text()

            if page_text:
                all_text.append(page_text)

        doc.close()

        extracted_text = "\n".join(all_text).strip()

        if len(extracted_text) == 0:
            return {
                "success": False,
                "text": "",
                "message": "No readable text found in the PDF."
            }

        return {
            "success": True,
            "text": extracted_text,
            "message": "PDF text extracted successfully.",
            "pages": len(all_text)
        }

    except Exception as e:
        return {
            "success": False,
            "text": "",
            "message": str(e)
        }


def extract_text_from_image(image_path):
    try:
        image = Image.open(image_path)

        extracted_text = pytesseract.image_to_string(image)
        extracted_text = extracted_text.strip()

        if len(extracted_text) == 0:
            return {
                "success": False,
                "text": "",
                "message": "No readable text found in the image."
            }

        return {
            "success": True,
            "text": extracted_text,
            "message": "Image text extracted successfully."
        }

    except Exception as e:
        return {
            "success": False,
            "text": "",
            "message": str(e)
        }
