# OmniParser V2 - Fixed & Enhanced

This is a **fixed and enhanced version** of Microsoft's OmniParser with several critical bug fixes and improvements for modern environments.

## 🚀 Key Improvements

### ✅ **Compatibility Fixes**
- **PaddleOCR compatibility** - Removed deprecated parameters that cause crashes
- **Florence2 Flash Attention** - Added support for optimal GPU performance
- **OCR result parsing** - Fixed handling of new PaddleOCR API format
- **Transformers compatibility** - Works with modern transformers library versions

### ✅ **Enhanced Features**
- **Explicit element IDs** - Visual labels now match JSON indices exactly
- **Fixed interactivity detection** - Smarter detection of clickable elements
- **GPU optimization** - Better memory usage with 24GB+ GPUs
- **Clear visualizations** - ID numbers that correspond directly to JSON data

### ✅ **Jupyter/Colab Ready**
- **Single cell execution** - Run everything in one notebook cell
- **Auto-installation** - Automatically installs all dependencies
- **Error handling** - Robust error handling for various environments

## 🔧 Original Issues Fixed

1. **PaddleOCR crashes** with `use_dilation=True` parameter
2. **Florence2 compatibility** issues with newer transformers
3. **ID mismatch** between visual labels and JSON indices
4. **Interactivity detection** - Text elements incorrectly marked as non-interactive
5. **Flash Attention** not enabled for optimal performance

## 📦 Installation & Usage

### Option 1: Single Notebook Cell
```python
# Copy this complete cell into Colab/Jupyter:
!pip install -q ultralytics==8.3.70 easyocr transformers==4.37.0 supervision==0.18.0 timm accelerate flash-attn --no-build-isolation

!git clone https://github.com/sonofsolomon/omni_parser_v2.git
!cd omni_parser_v2 && for f in icon_detect/{train_args.yaml,model.pt,model.yaml} icon_caption/{config.json,generation_config.json,model.safetensors}; do huggingface-cli download microsoft/OmniParser-v2.0 "$f" --local-dir weights; done
!cd omni_parser_v2 && mv weights/icon_caption weights/icon_caption_florence

import sys, os, torch, json, base64, io
from PIL import Image, ImageDraw
sys.path.append('/content/omni_parser_v2')
os.environ['TRANSFORMERS_OFFLINE'] = '0'

from util.utils import get_som_labeled_img, check_ocr_box, get_caption_model_processor, get_yolo_model

# Load models
device = 'cuda' if torch.cuda.is_available() else 'cpu'
som_model = get_yolo_model('/content/omni_parser_v2/weights/icon_detect/model.pt').to(device)
caption_model = get_caption_model_processor("florence2", "/content/omni_parser_v2/weights/icon_caption_florence", device)

# Process image
image_path = 'your_image.png'  # Change this
image = Image.open(image_path)
ocr_result, _ = check_ocr_box(image_path, display_img=False, output_bb_format='xyxy', use_paddleocr=False)
text, ocr_bbox = ocr_result

labeled_img, _, parsed = get_som_labeled_img(
    image_path, som_model, BOX_TRESHOLD=0.05, ocr_bbox=ocr_bbox,
    caption_model_processor=caption_model, ocr_text=text, batch_size=32
)

# Add explicit IDs
parsed_with_ids = [{'id': idx, **element} for idx, element in enumerate(parsed)]

# Save results
with open('output.json', 'w') as f:
    json.dump({"elements": parsed_with_ids}, f, indent=2)

print(f"✅ Success! Detected {len(parsed_with_ids)} elements")
```

## 🙏 Credits

Based on Microsoft's original [OmniParser](https://github.com/microsoft/OmniParser) with critical fixes for modern deployment.

Original paper: [OmniParser for Pure Vision Based GUI Agent](https://arxiv.org/abs/2408.00.00203)

## 📄 License

Same as original - MIT License for most components, AGPL for YOLO components.