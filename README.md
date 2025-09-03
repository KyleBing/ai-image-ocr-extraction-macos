# Multi-language OCR Application

A comprehensive OCR (Optical Character Recognition) application that extracts text from images supporting Chinese, English, and numbers.

## Features

- 🌏 **Multi-language Support**: Chinese (Simplified & Traditional), English, Numbers
- 📁 **Batch Processing**: Process all images in a directory automatically
- 🔧 **Image Preprocessing**: Automatic image enhancement for better OCR accuracy
- 📊 **Multiple Output Formats**: JSON, CSV, and TXT
- 📈 **Confidence Scoring**: OCR confidence levels for each extraction
- 🎯 **Progress Tracking**: Real-time progress with tqdm
- 📋 **Detailed Statistics**: Success rates and processing summary

## Prerequisites

Make sure you have Tesseract OCR installed on your system:

### macOS
```bash
brew install tesseract tesseract-lang
```

### Ubuntu/Debian
```bash
sudo apt-get install tesseract-ocr tesseract-ocr-chi-sim tesseract-ocr-chi-tra
```

### Windows
Download and install from: https://github.com/UB-Mannheim/tesseract/wiki

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. Place your images in the `./images` directory

## Usage

### Quick Start

Run the OCR application on all images in the `./images` directory:

```bash
python ocr_app.py
```

### Advanced Usage

```python
from ocr_app import ImageOCR

# Initialize with custom paths
ocr = ImageOCR(image_folder="./my_images", output_folder="./my_results")

# Process all images
results = ocr.process_all_images()

# Save results in specific format
ocr.save_results('json')  # Options: 'json', 'csv', 'txt', 'all'

# Get statistics
stats = ocr.get_statistics()
print(f"Success rate: {stats['success_rate']:.1f}%")
```

## Output

The application creates an `ocr_results` folder with:

- **JSON file**: Complete results with metadata
- **CSV file**: Tabular format for spreadsheet analysis
- **TXT file**: Human-readable text output

### Sample Output Structure

```json
{
  "filename": "img (1).jpeg",
  "filepath": "./images/img (1).jpeg", 
  "text": "Extracted text content...",
  "confidence": 89.5,
  "success": true,
  "timestamp": "2024-01-15T10:30:00"
}
```

## Supported Image Formats

- PNG, JPG, JPEG
- GIF, BMP, TIFF
- WebP

## Image Preprocessing

The application automatically applies:
- Grayscale conversion
- Noise reduction
- Contrast enhancement (OTSU thresholding)
- Multiple OCR attempts for best results

## Performance Tips

- **Image Quality**: Higher resolution images generally produce better results
- **Text Size**: Ensure text is at least 12px for optimal recognition
- **Contrast**: High contrast between text and background improves accuracy
- **Languages**: The app is configured for English + Chinese, modify `tesseract_config` for other languages

## Troubleshooting

### Common Issues

1. **"tesseract not found"**: Ensure Tesseract is installed and in your PATH
2. **Poor OCR results**: Try improving image quality or contrast
3. **Memory issues**: Process images in smaller batches for large datasets

### Language Support

To add more languages, modify the `tesseract_config` in `ocr_app.py`:

```python
# Example for adding Japanese
self.tesseract_config = '--oem 3 --psm 6 -l eng+chi_sim+jpn'
```

Available language codes: https://tesseract-ocr.github.io/tessdoc/Data-Files-in-different-versions.html

## Example Results

The application will display real-time progress:

```
Found 723 images to process...
Processing images: 100%|████████████| 723/723 [05:30<00:00,  2.19it/s]
✅ img (1).jpeg: Invoice #2024-001 Amount: $150.00...
✅ img (2).jpeg: 收据编号：2024-002 金额：¥1200...
⚪ img (3).jpeg: No text detected
❌ img (4).jpeg: Could not read image

===============================================================
OCR PROCESSING SUMMARY
===============================================================
Total images processed: 723
Successful OCR: 695
Images with text: 621
Success rate: 96.1%
Text detection rate: 85.9%
Average confidence: 87.3%
```

## License

MIT License - feel free to use for personal and commercial projects.
