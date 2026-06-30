
import gradio as gr

from pipeline import final_analysis_pipeline
from extractors import extract_text_from_url, extract_text_from_pdf, extract_text_from_image
from text_utils import safe_extract, analyze_long_text


MODELS_DIR = "models"


def format_analysis_result(result):
    if "error" in result:
        return f"## Error\n{result['error']}"

    fake_words = result["fake_news_explanation"].get("top_fake_indicators", [])
    real_words = result["fake_news_explanation"].get("top_real_indicators", [])

    fake_words_text = ", ".join([item["word"] for item in fake_words[:8]])
    real_words_text = ", ".join([item["word"] for item in real_words[:8]])

    toxicity_scores_text = "\n".join(
        [f"- **{label}:** {score}" for label, score in result["toxicity_scores"].items()]
    )

    output = f"""
# FactTox Analysis Result

## Content Type
**Detected type:** {result["content_type"]}

{result["content_type_note"]}

---

## Misinformation Analysis
**Prediction:** {result["misinformation_prediction"]}

**Fake / misleading probability:** {result["fake_probability"]}

**Misinformation risk:** {result["misinformation_risk"]}

---

## Toxicity Analysis
**Toxicity risk:** {result["toxicity_risk"]}

**Predicted toxicity labels:** {result["predicted_toxicity_labels"]}

### Toxicity scores
{toxicity_scores_text}

---

## Explanation

### Words pushing toward fake / misleading
{fake_words_text if fake_words_text else "No strong fake indicators found."}

### Words pushing toward real / reliable
{real_words_text if real_words_text else "No strong real indicators found."}

---

## Recommendation
{result["recommendation"]}

---

### Note
This tool gives a risk signal based on model patterns. It is not a final fact-checking authority.
"""
    return output


def format_long_text_result(result):
    if "error" in result:
        return f"## Error\n{result['error']}"

    chunk_lines = []

    for item in result["chunk_results"]:
        chunk_lines.append(
            f"""
### Chunk {item["chunk_id"]}
- Fake probability: {item["fake_probability"]}
- Misinformation risk: {item["misinformation_risk"]}
- Toxicity risk: {item["toxicity_risk"]}
- Content type: {item["content_type"]}
"""
        )

    chunk_text = "\n".join(chunk_lines)

    output = f"""
# Long Document Analysis Result

## Overall Result
**Number of chunks:** {result["number_of_chunks"]}

**Overall fake probability:** {result["overall_fake_probability"]}

**Overall misinformation risk:** {result["overall_misinformation_risk"]}

**Overall toxicity risk:** {result["overall_toxicity_risk"]}

---

## Chunk-wise Results
{chunk_text}

---

### Note
For long documents, the system splits text into chunks and reports the highest detected misinformation risk. This is a risk signal, not a final fact-check.
"""
    return output


def analyze_text_input(text):
    if text is None or len(text.strip()) == 0:
        return "Please enter some text to analyze."

    result = final_analysis_pipeline(text, models_dir=MODELS_DIR)
    return format_analysis_result(result)


def analyze_url_input(url):
    if url is None or len(url.strip()) == 0:
        return "Please enter a URL."

    extraction_result = extract_text_from_url(url)
    checked_result = safe_extract(extraction_result)

    if not checked_result["success"]:
        return f"## URL Extraction Failed\n{checked_result['message']}"

    analysis = analyze_long_text(checked_result["text"], models_dir=MODELS_DIR)

    preview = checked_result["text"][:800]

    return f"""
# URL Extraction Successful

## Extracted Text Preview
{preview}

---

{format_long_text_result(analysis)}
"""


def analyze_pdf_input(pdf_file):
    if pdf_file is None:
        return "Please upload a PDF file."

    pdf_path = pdf_file.name

    extraction_result = extract_text_from_pdf(pdf_path)
    checked_result = safe_extract(extraction_result)

    if not checked_result["success"]:
        return f"## PDF Extraction Failed\n{checked_result['message']}"

    analysis = analyze_long_text(checked_result["text"], models_dir=MODELS_DIR)

    preview = checked_result["text"][:800]

    return f"""
# PDF Extraction Successful

## Extracted Text Preview
{preview}

---

{format_long_text_result(analysis)}
"""


def analyze_image_input(image_file):
    if image_file is None:
        return "Please upload an image or screenshot."

    image_path = image_file.name

    extraction_result = extract_text_from_image(image_path)
    checked_result = safe_extract(extraction_result, min_chars=50)

    if not checked_result["success"]:
        return f"## Image OCR Failed\n{checked_result['message']}"

    result = final_analysis_pipeline(checked_result["text"], models_dir=MODELS_DIR)

    preview = checked_result["text"][:800]

    return f"""
# Image OCR Successful

## Extracted Text Preview
{preview}

---

{format_analysis_result(result)}
"""


about_text = """
# About FactTox

FactTox is a multimodal misinformation and toxicity risk detection system.

It supports:

- Text input
- URL/article input
- PDF input
- Image/screenshot OCR input

## Models Used

### Misinformation Model
The misinformation model uses TF-IDF features with Logistic Regression trained on fake/real news data.

### Toxicity Model
The toxicity model uses TF-IDF features with One-vs-Rest Logistic Regression trained on multi-label toxicity data.

## Explainability

The system shows words that influenced the model prediction using TF-IDF feature contribution.

## Important Limitation

FactTox is not a final fact-checker. It gives a risk signal based on text patterns learned from training data. Real-world verification still requires source checking, evidence retrieval, and human judgement.

## Future Improvements

- External validation on LIAR, COVID-19 fake news, FakeNewsNet, Davidson, and HateXplain
- Improved fake-news v2 model using combined datasets
- Better real-world claim detection
- Evidence retrieval for fact-checking
"""


with gr.Blocks(title="FactTox") as demo:
    gr.Markdown(
        """
        # FactTox: Multimodal Misinformation and Toxicity Risk Detector

        Analyze text, URLs, PDFs, and screenshots for misinformation risk, toxicity risk, content type, and explanation words.
        """
    )

    with gr.Tab("Text Analyzer"):
        text_input = gr.Textbox(
            lines=10,
            label="Enter text",
            placeholder="Paste a news article, claim, social media post, or message here..."
        )
        text_button = gr.Button("Analyze Text")
        text_output = gr.Markdown()
        text_button.click(analyze_text_input, inputs=text_input, outputs=text_output)

    with gr.Tab("URL Analyzer"):
        url_input = gr.Textbox(
            label="Enter article URL",
            placeholder="Paste a news/article URL here..."
        )
        url_button = gr.Button("Analyze URL")
        url_output = gr.Markdown()
        url_button.click(analyze_url_input, inputs=url_input, outputs=url_output)

    with gr.Tab("PDF Analyzer"):
        pdf_input = gr.File(
            label="Upload PDF",
            file_types=[".pdf"]
        )
        pdf_button = gr.Button("Analyze PDF")
        pdf_output = gr.Markdown()
        pdf_button.click(analyze_pdf_input, inputs=pdf_input, outputs=pdf_output)

    with gr.Tab("Image Analyzer"):
        image_input = gr.File(
            label="Upload image or screenshot",
            file_types=[".png", ".jpg", ".jpeg"]
        )
        image_button = gr.Button("Analyze Image")
        image_output = gr.Markdown()
        image_button.click(analyze_image_input, inputs=image_input, outputs=image_output)

    with gr.Tab("About"):
        gr.Markdown(about_text)


if __name__ == "__main__":
    demo.launch()
