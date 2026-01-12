import cv2
import numpy as np
import pytesseract
import re
import json

# -------------------------------
# CONFIG
# -------------------------------
IMAGE_PATH = "aligned_label.jpg"
TESSERACT_CONFIG = "--oem 3 --psm 6"

# -------------------------------
# STEP 1: LOAD IMAGE
# -------------------------------
image = cv2.imread(IMAGE_PATH)
if image is None:
    raise RuntimeError(f"Could not load image: {IMAGE_PATH}")

print(f"Image size: {image.shape}")

# Skip label detection - image should already be aligned
processed = image.copy()

# -------------------------------
# STEP 2: PREPROCESS FOR OCR
# -------------------------------
def preprocess_for_ocr(img):
    """Try multiple preprocessing methods, return best text"""
    results = []
    
    # Scale up for better OCR
    scale = 2
    resized = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    
    # Method 1: Otsu threshold
    _, thresh1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    results.append(pytesseract.image_to_string(thresh1, config=TESSERACT_CONFIG))
    
    # Method 2: Adaptive threshold
    thresh2 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY, 11, 2)
    results.append(pytesseract.image_to_string(thresh2, config=TESSERACT_CONFIG))
    
    # Method 3: CLAHE enhanced
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    results.append(pytesseract.image_to_string(enhanced, config=TESSERACT_CONFIG))
    
    # Method 4: Denoise + threshold
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    _, thresh4 = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    results.append(pytesseract.image_to_string(thresh4, config=TESSERACT_CONFIG))
    
    # Return the result with most content
    return max(results, key=len)

text = preprocess_for_ocr(processed)

print("==== RAW OCR TEXT ====")
print(text)
print("=" * 40)

# -------------------------------
# STEP 3: FIELD EXTRACTION (MSI Format)
# -------------------------------
def extract_field(pattern, text):
    match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
    return match.group(1).strip() if match else "Not specified"

def clean_value(value):
    if value == "Not specified":
        return value
    value = re.sub(r'\s*[\|\}\]\[\{\\].*$', '', value)
    value = re.sub(r'[_\|]+$', '', value)
    value = re.sub(r'\s+', ' ', value)
    return value.strip()

# Extract all fields
specs = {
    "model_name": clean_value(extract_field(r"(GF\d+\s*Thin\s*\d*\w*)", text)),
    "mkt_name": clean_value(extract_field(r"MKT\s*NAME\s*[:\-]?\s*[:\-]?\s*(.+)", text)),
    "product_sku": clean_value(extract_field(r"Product\s*SKU\s*[:\-]?\s*(.+)", text)),
    "erp_pn": clean_value(extract_field(r"ERP\s*P/?N\s*[:\-]?\s*(.+)", text)),
    "serial": clean_value(extract_field(r"S/?N\s*[:\-]?\s*([A-Z0-9]+)", text)),
    "ean_code": clean_value(extract_field(r"EAN\s*CODE[:\s]*(\d[\d\s]*\d)", text)),
    "color": clean_value(extract_field(r"Colou?r\s*[:\-]?\s*(.+)", text)),
    "display": clean_value(extract_field(r"L[Ee][Dd]\s*Panel\s*[:\-]?\s*(.+)", text)),
    "cpu": clean_value(extract_field(r"CPU\s*[:\-]?\s*(.+)", text)),
    "gpu": clean_value(extract_field(r"VGA\s*[:\-]?\s*(.+)", text)),
    "storage": clean_value(extract_field(r"HDD\s*[:\-]?\s*(.+)", text)),
    "ram": clean_value(extract_field(r"RAM\s*[:\-]?\s*(.+)", text)),
    "odd": clean_value(extract_field(r"ODD\s*[:\-]?\s*(.+)", text)),
    "wireless": clean_value(extract_field(r"RF\s*[:\-]?\s*(.+)", text)),
    "os": clean_value(extract_field(r"OS\s*[:\-]?\s*(.+)", text)),
    "keyboard": clean_value(extract_field(r"Keyboard\s*[:\-]?\s*(.+)", text)),
    "battery": clean_value(extract_field(r"Battery\s*[:\-]?\s*(.+)", text)),
    "part_no": clean_value(extract_field(r"PART\s*(?:NO)?[:\.\s]*([A-Z0-9\-]+)", text)),
}

# -------------------------------
# STEP 4: DESCRIPTION GENERATION
# -------------------------------
def generate_description(specs):
    parts = []
    
    if specs['display'] != "Not specified":
        parts.append(f"Écran {specs['display']}")
    if specs['cpu'] != "Not specified":
        parts.append(f"Processeur: {specs['cpu']}")
    if specs['os'] != "Not specified":
        parts.append(f"Système d'exploitation: {specs['os']}")
    if specs['ram'] != "Not specified":
        parts.append(f"Mémoire RAM: {specs['ram']}")
    if specs['storage'] != "Not specified":
        parts.append(f"Disque dur: {specs['storage']}")
    if specs['gpu'] != "Not specified":
        parts.append(f"Carte graphique: {specs['gpu']}")
    if specs['wireless'] != "Not specified":
        parts.append(f"Connectivité: {specs['wireless']}")
    if specs['keyboard'] != "Not specified":
        parts.append(f"Clavier: {specs['keyboard']}")
    if specs['color'] != "Not specified":
        parts.append(f"Couleur: {specs['color']}")
    if specs['battery'] != "Not specified":
        parts.append(f"Batterie: {specs['battery']}")
    
    return " - ".join(parts) if parts else "No specs extracted"

description = generate_description(specs)

# -------------------------------
# OUTPUT
# -------------------------------
print("\n==== EXTRACTED SPECS ====")
for k, v in specs.items():
    print(f"{k}: {v}")

print("\n==== GENERATED DESCRIPTION ====\n")
print(description)

# -------------------------------
# SAVE TO JSON
# -------------------------------
output_data = {
    "specs": specs,
    "description": description
}

with open("extracted_specs.json", "w", encoding="utf-8") as f:
    json.dump(output_data, f, indent=4, ensure_ascii=False)

print("\n==== SAVED TO extracted_specs.json ====")
