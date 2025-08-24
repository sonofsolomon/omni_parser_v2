"""
OMNIPARSER V2 - COMPLETE SINGLE CELL EXECUTION
Copy this entire file content into a Colab/Jupyter cell
"""

# ============================================
# INSTALLATION & SETUP
# ============================================
!pip install -q ultralytics==8.3.70 easyocr transformers==4.37.0 supervision==0.18.0 timm accelerate
!pip install -q flash-attn --no-build-isolation

# Clone repository (this one with fixes)
!git clone https://github.com/sonofsolomon/omni_parser_v2.git 2>/dev/null || echo 'Already cloned'

# Download model weights
!cd omni_parser_v2 && for f in icon_detect/{train_args.yaml,model.pt,model.yaml} icon_caption/{config.json,generation_config.json,model.safetensors}; do huggingface-cli download microsoft/OmniParser-v2.0 "$f" --local-dir weights 2>/dev/null; done
!cd omni_parser_v2 && mv weights/icon_caption weights/icon_caption_florence 2>/dev/null || true

# ============================================
# RUN OMNIPARSER
# ============================================
import sys, os, torch, json, base64, io
from PIL import Image, ImageDraw, ImageFont
import re
from IPython.display import Image as Img, display

sys.path.append('/content/omni_parser_v2')
os.environ['TRANSFORMERS_OFFLINE'] = '0'

from util.utils import get_som_labeled_img, check_ocr_box, get_caption_model_processor, get_yolo_model

# Load models with GPU optimization
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Loading models on {device}...")

som_model = get_yolo_model('/content/omni_parser_v2/weights/icon_detect/model.pt').to(device)
caption_model = get_caption_model_processor(
    "florence2", 
    "/content/omni_parser_v2/weights/icon_caption_florence", 
    device
)

# Process your image
image_path = 'your_image.png'  # ← CHANGE THIS TO YOUR IMAGE
image = Image.open(image_path)
print(f"Processing image: {image_path} ({image.size})")

# Run OCR
ocr_result, _ = check_ocr_box(
    image_path, 
    display_img=False, 
    output_bb_format='xyxy', 
    use_paddleocr=False  # Use EasyOCR (more reliable)
)
text, ocr_bbox = ocr_result

# Run OmniParser with Florence2 captions
print("Running OmniParser with Florence2...")
labeled_img, _, parsed = get_som_labeled_img(
    image_path, 
    som_model, 
    BOX_TRESHOLD=0.05, 
    ocr_bbox=ocr_bbox,
    caption_model_processor=caption_model, 
    ocr_text=text, 
    batch_size=32,
    use_local_semantics=True
)

# Add explicit IDs and fix interactivity
print("Adding IDs and fixing interactivity...")
parsed_with_ids = []
interactive_patterns = [
    r'sign in', r'cart', r'orders', r'customer service', r'shop', 
    r'search', r'explore', r'home', r'help', r'support', r'buy', r'click'
]
interactive_regex = re.compile('|'.join(interactive_patterns), re.IGNORECASE)

for idx, element in enumerate(parsed):
    # Add explicit ID
    element_with_id = {'id': idx, **element}
    
    # Fix interactivity for text elements that should be clickable
    if (element.get('type') == 'text' and 
        not element.get('interactivity', False)):
        content = element.get('content', '')
        if interactive_regex.search(content):
            element_with_id['interactivity'] = True
    
    parsed_with_ids.append(element_with_id)

# Create clear visualization with matching IDs
print("Creating visualization...")
vis_image = image.copy()
draw = ImageDraw.Draw(vis_image)

try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 14)
except:
    font = ImageFont.load_default()

colors = {'text': 'red', 'icon': 'blue'}

for element in parsed_with_ids:
    bbox = element.get('bbox', [])
    if len(bbox) == 4:
        # Convert relative to absolute coordinates
        x1, y1 = int(bbox[0] * image.width), int(bbox[1] * image.height)
        x2, y2 = int(bbox[2] * image.width), int(bbox[3] * image.height)
        
        # Draw bounding box
        color = colors.get(element.get('type'), 'green')
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        
        # Draw ID label
        label = f"ID:{element['id']}"
        draw.rectangle([x1-2, y1-18, x1+len(label)*8, y1-2], fill='white', outline=color)
        draw.text((x1, y1-16), label, fill=color, font=font)

vis_image.save('omniparser_result.png')

# Save comprehensive JSON output
output_data = {
    "metadata": {
        "image_path": image_path,
        "image_size": list(image.size),
        "total_elements": len(parsed_with_ids),
        "model_info": {
            "device": device,
            "florence2": True,
            "flash_attention": device == 'cuda'
        }
    },
    "elements": parsed_with_ids
}

with open('omniparser_output.json', 'w') as f:
    json.dump(output_data, f, indent=2)

# Display results
print("\n" + "="*50)
print("🎉 OMNIPARSER V2 RESULTS")
print("="*50)

text_count = sum(1 for e in parsed_with_ids if e.get('type') == 'text')
icon_count = sum(1 for e in parsed_with_ids if e.get('type') == 'icon')
interactive_count = sum(1 for e in parsed_with_ids if e.get('interactivity', False))

print(f"📊 Total elements: {len(parsed_with_ids)}")
print(f"📝 Text elements: {text_count}")
print(f"🖼️  Icon elements: {icon_count}")
print(f"👆 Interactive elements: {interactive_count}")

print(f"\n🗂️  Files created:")
print(f"   • omniparser_result.png (visualization)")
print(f"   • omniparser_output.json (complete data)")

print(f"\n🔍 Sample elements:")
for i in range(min(5, len(parsed_with_ids))):
    elem = parsed_with_ids[i]
    content = elem.get('content', 'N/A')[:40]
    interactive = "👆" if elem.get('interactivity') else "👁️"
    print(f"   ID {elem['id']:2d}: [{elem.get('type', 'unknown'):4s}] {interactive} {content}")

# Display the visualization
print(f"\n📸 Visualization (ID numbers match JSON indices):")
display(Img('omniparser_result.png', width=800))

print(f"\n✅ Success! IDs now match between image and JSON perfectly.")

# Memory usage info
if device == 'cuda':
    memory_used = torch.cuda.max_memory_allocated() / 1e9
    print(f"🔧 GPU memory used: {memory_used:.1f} GB")