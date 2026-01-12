import cv2
import numpy as np

# -------------------------------
# CONFIG
# -------------------------------
SCANNED_PATH = 'scanned-form3.jpg'  # Input: angled photo of MSI box label
OUTPUT_ALIGNED = 'aligned_label.jpg'

# Target size based on clean label (scanned-form5)
TARGET_WIDTH = 480
TARGET_HEIGHT = 740

# -------------------------------
# STEP 1: LOAD IMAGE
# -------------------------------
image = cv2.imread(SCANNED_PATH)
if image is None:
    raise ValueError(f"Could not load image: {SCANNED_PATH}")

print(f"Original size: {image.shape}")

# -------------------------------
# STEP 2: FIND THE WHITE LABEL ON DARK BOX
# -------------------------------
def find_label(img):
    """Find the white label on the dark MSI box"""
    # Convert to different color spaces for better detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Method 1: Detect white/light regions in HSV
    # White has low saturation and high value
    lower_white = np.array([0, 0, 180])
    upper_white = np.array([180, 60, 255])
    mask_white = cv2.inRange(hsv, lower_white, upper_white)
    
    # Method 2: Also try grayscale threshold
    _, mask_gray = cv2.threshold(gray, 170, 255, cv2.THRESH_BINARY)
    
    # Combine masks
    mask = cv2.bitwise_or(mask_white, mask_gray)
    
    # Clean up the mask
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    
    # Save debug mask
    cv2.imwrite("debug_mask.jpg", mask)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
    
    # Find the largest rectangular contour (the label)
    best_contour = None
    best_score = 0
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        img_area = img.shape[0] * img.shape[1]
        
        # Label should be 5-70% of image
        if not (0.05 * img_area < area < 0.7 * img_area):
            continue
        
        # Check if roughly rectangular (aspect ratio)
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = max(w, h) / min(w, h) if min(w, h) > 0 else 0
        
        # Label aspect ratio should be roughly 1.5-2.5 (portrait)
        if aspect < 1.2 or aspect > 3.0:
            continue
        
        # Score based on area and rectangularity
        rect_area = w * h
        rectangularity = area / rect_area if rect_area > 0 else 0
        score = area * rectangularity
        
        if score > best_score:
            best_score = score
            best_contour = cnt
    
    if best_contour is None:
        return None
    
    # Get the minimum area rectangle (handles rotation)
    rect = cv2.minAreaRect(best_contour)
    box = cv2.boxPoints(rect)
    box = np.intp(box)
    
    return box

def order_points(pts):
    """Order points: top-left, top-right, bottom-right, bottom-left"""
    rect = np.zeros((4, 2), dtype="float32")
    
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left
    rect[2] = pts[np.argmax(s)]  # bottom-right
    
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left
    
    return rect

def extract_and_straighten(img, corners, target_w, target_h):
    """Extract and straighten the label"""
    rect = order_points(corners.astype("float32"))
    
    # Check if label is landscape (wider than tall) - need to determine orientation
    width = np.linalg.norm(rect[1] - rect[0])
    height = np.linalg.norm(rect[3] - rect[0])
    
    # If width > height, the label is landscape in the image
    if width > height:
        # Swap target dimensions
        dst = np.array([
            [0, 0],
            [target_h - 1, 0],
            [target_h - 1, target_w - 1],
            [0, target_w - 1]
        ], dtype="float32")
        M = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(img, M, (target_h, target_w))
        # Rotate to portrait
        warped = cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        dst = np.array([
            [0, 0],
            [target_w - 1, 0],
            [target_w - 1, target_h - 1],
            [0, target_h - 1]
        ], dtype="float32")
        M = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(img, M, (target_w, target_h))
    
    return warped

# -------------------------------
# STEP 3: PROCESS
# -------------------------------
print("Detecting label...")
corners = find_label(image)

if corners is not None:
    print(f"Label found with corners:\n{corners}")
    
    # Draw debug image
    debug_img = image.copy()
    cv2.drawContours(debug_img, [corners], 0, (0, 255, 0), 3)
    for i, pt in enumerate(corners):
        cv2.circle(debug_img, tuple(pt), 8, (0, 0, 255), -1)
        cv2.putText(debug_img, str(i), tuple(pt), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.imwrite("debug_corners.jpg", debug_img)
    print("Saved debug_corners.jpg")
    
    # Extract and straighten
    aligned = extract_and_straighten(image, corners, TARGET_WIDTH, TARGET_HEIGHT)
    
    # Check if the image is upside down (GF75 should be at top)
    # We'll save it and let description.py handle OCR
    cv2.imwrite(OUTPUT_ALIGNED, aligned)
    print(f"\nSuccess! Saved to: {OUTPUT_ALIGNED}")
    print(f"Output size: {aligned.shape}")
else:
    print("ERROR: Could not detect label")
    print("Trying fallback: using entire image...")
    # Fallback: just resize the image
    h, w = image.shape[:2]
    if w > h:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    aligned = cv2.resize(image, (TARGET_WIDTH, TARGET_HEIGHT))
    cv2.imwrite(OUTPUT_ALIGNED, aligned)
    print(f"Saved resized image to: {OUTPUT_ALIGNED}")