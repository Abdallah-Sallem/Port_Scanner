import cv2
import numpy as np
import pytesseract
import re
import json

# -------------------------------
# CONFIG
# -------------------------------
IMAGE_PATH = "scanned-form11.jpg"  # Update this to your image filename
TESSERACT_CONFIG = "--oem 3 --psm 6"

# -------------------------------
# STEP 1: LOAD IMAGE
# -------------------------------
image = cv2.imread(IMAGE_PATH)
if image is None:
    raise RuntimeError(f"Could not load image: {IMAGE_PATH}")

# -------------------------------
# STEP 2: TRY TO DETECT AND EXTRACT LABEL REGION
# -------------------------------
def detect_label(img):
    """Try to detect the white label region and extract it"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Threshold to find white regions (the label)
    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        area = cv2.contourArea(c)
        
        # Look for rectangular region with significant area
        if len(approx) == 4 and area > (img.shape[0] * img.shape[1] * 0.1):
            return approx
    return None

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def extract_label(img, contour):
    """Apply perspective transform to extract the label"""
    pts = contour.reshape(4, 2)
    rect = order_points(pts.astype("float32"))
    
    # Calculate dimensions
    widthA = np.linalg.norm(rect[2] - rect[3])
    widthB = np.linalg.norm(rect[1] - rect[0])
    heightA = np.linalg.norm(rect[1] - rect[2])
    heightB = np.linalg.norm(rect[0] - rect[3])
    
    w = int(max(widthA, widthB))
    h = int(max(heightA, heightB))
    
    dst = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(img, M, (w, h))

# Try to detect and extract label
label_contour = detect_label(image)
if label_contour is not None:
    print("Label detected, applying perspective correction...")
    processed = extract_label(image, label_contour)
else:
    print("No label detected, using original image...")
    processed = image.copy()

# -------------------------------
# STEP 3: PREPROCESS FOR OCR
# -------------------------------
def preprocess_for_ocr(img):
    """Multiple preprocessing attempts, return best text"""
    results = []
    
    # Scale up
    scale = 2
    resized = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    
    # Method 1: Simple threshold
    _, thresh1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    results.append(pytesseract.image_to_string(thresh1, config=TESSERACT_CONFIG))
    
    # Method 2: Adaptive threshold
    thresh2 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY, 11, 2)
    results.append(pytesseract.image_to_string(thresh2, config=TESSERACT_CONFIG))
    
    # Method 3: Denoise + CLAHE
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    results.append(pytesseract.image_to_string(enhanced, config=TESSERACT_CONFIG))
    
    # Method 4: Direct grayscale
    results.append(pytesseract.image_to_string(gray, config=TESSERACT_CONFIG))
    
    # Return the result with most content
    return max(results, key=len)

text = preprocess_for_ocr(processed)

print("==== RAW OCR TEXT ====")
print(text)
print("=" * 40)

# -------------------------------
# STEP 4: FIELD EXTRACTION (MSI Format)
# -------------------------------
def extract(pattern, text):
    match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
    return match.group(1).strip() if match else "Not specified"

def clean_value(value):
    """Clean up common OCR errors"""
    # Remove trailing garbage
    value = re.sub(r'\s*[\|\}\]\[\{].*$', '', value)
    return value.strip()

specs = {
    "model_name": clean_value(extract(r"(GF\d+\s*Thin\s*\w+)", text)),
    "mkt_name": clean_value(extract(r"MKT\s*NAME\s*[:\-]?\s*(.+)", text)),
    "product_sku": clean_value(extract(r"Product\s*SKU\s*[:\-]?\s*(.+)", text)),
    "erp_pn": clean_value(extract(r"ERP\s*P/?N\s*[:\-]?\s*(.+)", text)),
    "serial": clean_value(extract(r"S/?N\s*[:\-]?\s*([A-Z0-9]+)", text)),
    "part_no": clean_value(extract(r"PART\s*(?:NO\.?|NUMBER)\s*[:\-]?\s*(.+)", text)),
    "color": clean_value(extract(r"Color\s*[:\-]?\s*(.+)", text)),
    "display": clean_value(extract(r"L[Ee][Dd]\s*Panel\s*[:\-]?\s*(.+)", text)),
    "cpu": clean_value(extract(r"CPU\s*[:\-]?\s*(.+)", text)),
    "gpu": clean_value(extract(r"VGA\s*[:\-]?\s*(.+)", text)),
    "storage": clean_value(extract(r"HDD\s*[:\-]?\s*(.+)", text)),
    "ram": clean_value(extract(r"RAM\s*[:\-]?\s*(.+)", text)),
    "odd": clean_value(extract(r"ODD\s*[:\-]?\s*(.+)", text)),
    "wireless": clean_value(extract(r"RF\s*[:\-]?\s*(.+)", text)),
    "os": clean_value(extract(r"OS\s*[:\-]?\s*(.+)", text)),
    "keyboard": clean_value(extract(r"Keyboard\s*[:\-]?\s*(.+)", text)),
    "battery": clean_value(extract(r"Battery\s*[:\-]?\s*(.+)", text)),
}

# Try to get model from header if MKT NAME failed
if specs["model_name"] == "Not specified":
    header_match = re.search(r"(GF\d+\s*Thin\s*\d+\w*)", text, re.IGNORECASE)
    if header_match:
        specs["model_name"] = header_match.group(1)

# -------------------------------
# STEP 5: DESCRIPTION GENERATION
# -------------------------------
def generate_description(specs):
    parts = []
    
    # Display
    if specs['display'] != "Not specified":
        parts.append(f"Écran {specs['display']}")
    
    # CPU
    if specs['cpu'] != "Not specified":
        parts.append(f"Processeur: {specs['cpu']}")
    
    # OS
    if specs['os'] != "Not specified":
        parts.append(f"Système d'exploitation: {specs['os']}")
    
    # RAM
    if specs['ram'] != "Not specified":
        parts.append(f"Mémoire RAM: {specs['ram']}")
    
    # Storage
    if specs['storage'] != "Not specified":
        parts.append(f"Disque dur: {specs['storage']}")
    
    # GPU
    if specs['gpu'] != "Not specified":
        parts.append(f"Carte graphique: {specs['gpu']}")
    
    # Wireless
    if specs['wireless'] != "Not specified":
        parts.append(f"Connectivité: {specs['wireless']}")
    
    # Keyboard
    if specs['keyboard'] != "Not specified":
        parts.append(f"Clavier: {specs['keyboard']}")
    
    # Color
    if specs['color'] != "Not specified":
        parts.append(f"Couleur: {specs['color']}")
    
    # Battery
    if specs['battery'] != "Not specified":
        parts.append(f"Batterie: {specs['battery']}")
    
    return " - ".join(parts)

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

json_filename = "extracted_specs.json"
with open(json_filename, "w", encoding="utf-8") as f:
    json.dump(output_data, f, indent=4, ensure_ascii=False)

print(f"\n==== SAVED TO {json_filename} ====")
