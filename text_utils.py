
import pipeline


def safe_extract(extraction_result, min_chars=100):
    if extraction_result is None:
        return {
            "success": False,
            "text": "",
            "message": "No extraction result found."
        }

    if extraction_result.get("success") == False:
        return extraction_result

    text = extraction_result.get("text", "").strip()

    if len(text) < min_chars:
        return {
            "success": False,
            "text": text,
            "message": "Extracted text is too short for reliable analysis."
        }

    return {
        "success": True,
        "text": text,
        "message": "Extracted text is suitable for analysis."
    }


def chunk_text(text, chunk_size=1200, overlap=200):
    text = str(text).strip()

    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        chunks.append(chunk.strip())

        start = end - overlap

    return chunks


def analyze_long_text(text, models_dir="models"):
    chunks = chunk_text(text)

    chunk_results = []

    for i, chunk in enumerate(chunks):
        result = pipeline.final_analysis_pipeline(
            chunk,
            models_dir=models_dir
        )

        chunk_results.append({
            "chunk_id": i + 1,
            "fake_probability": result.get("fake_probability"),
            "misinformation_risk": result.get("misinformation_risk"),
            "toxicity_risk": result.get("toxicity_risk"),
            "content_type": result.get("content_type", "not_available"),
            "recommendation": result.get("recommendation")
        })

    max_fake_probability = max(item["fake_probability"] for item in chunk_results)

    if max_fake_probability >= 0.75:
        overall_misinformation_risk = "High"
    elif max_fake_probability >= 0.45:
        overall_misinformation_risk = "Medium"
    else:
        overall_misinformation_risk = "Low"

    toxicity_risks = [item["toxicity_risk"] for item in chunk_results]

    if "High" in toxicity_risks:
        overall_toxicity_risk = "High"
    elif "Medium" in toxicity_risks:
        overall_toxicity_risk = "Medium"
    else:
        overall_toxicity_risk = "Low"

    return {
        "number_of_chunks": len(chunks),
        "overall_fake_probability": round(float(max_fake_probability), 4),
        "overall_misinformation_risk": overall_misinformation_risk,
        "overall_toxicity_risk": overall_toxicity_risk,
        "chunk_results": chunk_results
    }
