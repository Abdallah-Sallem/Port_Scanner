"""
MSI Label Extraction Pipeline
Usage: python run_pipeline.py <image_path>

This script:
1. Takes an angled photo of an MSI laptop box label
2. Detects and straightens the label
3. Extracts specs using OCR
4. Saves results to JSON
"""

import subprocess
import sys
import os

def run_pipeline(image_path):
    # Update Form.py config
    form_py = "Form.py"
    
    # Read Form.py
    with open(form_py, 'r') as f:
        content = f.read()
    
    # Update SCANNED_PATH
    import re
    content = re.sub(
        r"SCANNED_PATH = '[^']*'",
        f"SCANNED_PATH = '{image_path}'",
        content
    )
    
    with open(form_py, 'w') as f:
        f.write(content)
    
    print(f"=== STEP 1: Aligning {image_path} ===")
    result = subprocess.run([sys.executable, "Form.py"], capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print("Errors:", result.stderr)
    
    print("\n=== STEP 2: Extracting specs ===")
    result = subprocess.run([sys.executable, "description.py"], capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print("Errors:", result.stderr)
    
    print("\n=== PIPELINE COMPLETE ===")
    print("Output files:")
    print("  - aligned_label.jpg (straightened label)")
    print("  - extracted_specs.json (extracted data)")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python run_pipeline.py <image_path>")
        print("Example: python run_pipeline.py scanned-form55.jpg")
        sys.exit(1)
    
    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print(f"Error: File not found: {image_path}")
        sys.exit(1)
    
    run_pipeline(image_path)
