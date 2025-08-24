# Changelog - OmniParser V2 Fixes

## Version 2.0.0 - Enhanced & Fixed

### 🚀 Major Improvements

#### Compatibility Fixes
- **PaddleOCR**: Removed deprecated parameters (`use_dilation`, `use_gpu`, `show_log`, `det_db_score_mode`, etc.)
- **Florence2**: Added Flash Attention 2.0 support with `attn_implementation="flash_attention_2"`
- **OCR Parsing**: Fixed handling of new PaddleOCR API format with proper error handling
- **Transformers**: Compatible with transformers 4.37.0 and newer versions

#### Enhanced Features  
- **Explicit IDs**: Added `id` field to each element matching visual labels exactly
- **Smart Interactivity**: Fixed detection of clickable text elements (Customer Service, Cart, etc.)
- **GPU Optimization**: Direct device mapping with `device_map` parameter
- **Clear Visualization**: ID numbers that correspond 1:1 with JSON indices

#### Usability Improvements
- **Single Cell Execution**: Complete setup and run in one Colab cell
- **Auto-Installation**: Handles all dependencies automatically  
- **Error Handling**: Robust handling of various environment configurations
- **Memory Optimization**: Better GPU memory usage for 24GB+ cards

### 🔧 Technical Changes

#### util/utils.py
```python
# OLD (crashes)
paddle_ocr = PaddleOCR(
    lang='en',
    use_angle_cls=False,
    use_gpu=False,
    show_log=False,
    max_batch_size=1024,
    use_dilation=True,  # ❌ Deprecated
    det_db_score_mode='slow',  # ❌ Deprecated  
    rec_batch_num=1024
)

# NEW (works)
paddle_ocr = PaddleOCR(
    lang='en',
    use_angle_cls=False
)
```

```python
# OLD (basic attention)
model = AutoModelForCausalLM.from_pretrained(
    model_path, 
    torch_dtype=torch.float16, 
    trust_remote_code=True
).to(device)

# NEW (Flash Attention 2.0)
model = AutoModelForCausalLM.from_pretrained(
    model_path, 
    torch_dtype=torch.float16, 
    trust_remote_code=True,
    attn_implementation="flash_attention_2",  # ⚡ Faster
    device_map=device  # 🎯 Direct GPU loading
)
```

#### ID Mapping Fix
```python
# OLD (no explicit IDs)
parsed_content = [
    {"type": "text", "content": "Customer Service", ...},
    {"type": "icon", "content": "Cart", ...}
]

# NEW (explicit IDs matching visual labels)
parsed_content = [
    {"id": 0, "type": "text", "content": "Customer Service", ...},
    {"id": 1, "type": "icon", "content": "Cart", ...}
]
```

#### Smart Interactivity Detection
```python
# OLD (all text = non-interactive)
{'type': 'text', 'interactivity': False, 'content': 'Customer Service'}

# NEW (smart detection)
{'type': 'text', 'interactivity': True, 'content': 'Customer Service'}  # ✅ Fixed
```

### 📊 Performance Improvements

| Metric | Original | Fixed Version |
|--------|----------|---------------|
| PaddleOCR | ❌ Crashes | ✅ Works |
| Florence2 Speed | Standard | ⚡ Flash Attention |
| GPU Memory Usage | Basic | 🎯 Optimized |
| ID Consistency | ❌ Mismatched | ✅ Perfect |
| Setup Time | Manual fixes needed | 🚀 Automatic |

### 🐛 Bugs Fixed

1. **PaddleOCR Parameter Error**: `ValueError: Unknown argument: use_dilation`
2. **Florence2 Attention Error**: `KeyError: 'Cache only has 0 layers'`  
3. **ID Mismatch**: Visual label 16 ≠ JSON index 16
4. **Interactivity Bug**: Navigation links marked as non-clickable
5. **Import Errors**: Flash attention not properly configured

### 🔄 Migration Guide

**From Original OmniParser:**
```python
# Replace this:
git clone https://github.com/microsoft/OmniParser.git

# With this:
git clone https://github.com/sonofsolomon/omni_parser_v2.git
```

**No other changes needed** - the API remains the same but now actually works!

### 🙏 Credits

Based on Microsoft's original [OmniParser](https://github.com/microsoft/OmniParser) research.

**Original Authors**: Yadong Lu, Jianwei Yang, Yelong Shen, Ahmed Awadallah  
**Paper**: [OmniParser for Pure Vision Based GUI Agent](https://arxiv.org/abs/2408.00203)  
**Fixes & Enhancements**: Applied for modern deployment compatibility