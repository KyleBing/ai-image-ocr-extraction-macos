import os
import json
import csv
from datetime import datetime
import pytesseract
from PIL import Image
import cv2
import numpy as np
from tqdm import tqdm

def process_all_images():
    """
    Process all images in images_all folder using chinese_block OCR
    """
    image_folder = "./images_all"
    output_folder = "./ocr_results"
    
    # Create output folder
    os.makedirs(output_folder, exist_ok=True)
    
    # Get all image files
    image_files = []
    for file in os.listdir(image_folder):
        if file.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff', '.webp')):
            image_files.append(os.path.join(image_folder, file))
    
    print(f"🎯 开始处理 {len(image_files)} 个图像文件")
    print("使用 chinese_block 配置 (PSM 4)")
    print("=" * 60)
    
    # OCR configuration
    config = '--oem 1 --psm 4 -c preserve_interword_spaces=1 -l chi_sim'
    
    results = []
    successful = 0
    
    # Process each image
    for image_path in tqdm(image_files, desc="OCR处理"):
        try:
            # Read image
            image = cv2.imread(image_path)
            if image is None:
                continue
            
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Apply CLAHE enhancement
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced = clahe.apply(gray)
            
            # Extract text
            text = pytesseract.image_to_string(enhanced, config=config)
            
            # Get confidence
            try:
                data = pytesseract.image_to_data(enhanced, config=config, output_type=pytesseract.Output.DICT)
                confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
                avg_confidence = sum(confidences) / len(confidences) if confidences else 0
            except:
                avg_confidence = 50
            
            # Clean text
            text = text.strip()
            
            result = {
                'filename': os.path.basename(image_path),
                'filepath': image_path,
                'text': text,
                'confidence': avg_confidence,
                'success': bool(text),
                'timestamp': datetime.now().isoformat()
            }
            
            results.append(result)
            
            if result['success']:
                successful += 1
                
                # Show first 10 successful results
                if successful <= 10:
                    text_preview = text[:80].replace('\n', ' ') + "..." if len(text) > 80 else text
                    print(f"✅ {result['filename']}: {text_preview}")
            
        except Exception as e:
            result = {
                'filename': os.path.basename(image_path),
                'filepath': image_path,
                'text': '',
                'confidence': 0,
                'success': False,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
            results.append(result)
    
    # Print summary
    print(f"\n📊 处理完成!")
    print(f"总图像数: {len(results)}")
    print(f"成功提取: {successful}")
    print(f"成功率: {successful/len(results)*100:.1f}%")
    
    if successful > 0:
        avg_confidence = sum(r['confidence'] for r in results if r['success']) / successful
        print(f"平均置信度: {avg_confidence:.1f}%")
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # JSON
    json_file = os.path.join(output_folder, f"all_images_ocr_{timestamp}.json")
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"📄 JSON结果: {json_file}")
    
    # CSV
    csv_file = os.path.join(output_folder, f"all_images_ocr_{timestamp}.csv")
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['filename', 'success', 'confidence', 'text_length', 'text']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for result in results:
            writer.writerow({
                'filename': result['filename'],
                'success': result['success'],
                'confidence': result['confidence'],
                'text_length': len(result['text']),
                'text': result['text']
            })
    print(f"📊 CSV结果: {csv_file}")
    
    # Text summary
    txt_file = os.path.join(output_folder, f"all_images_ocr_{timestamp}.txt")
    with open(txt_file, 'w', encoding='utf-8') as f:
        f.write(f"所有图像OCR结果 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")
        
        successful_results = [r for r in results if r['success']]
        for i, result in enumerate(successful_results, 1):
            f.write(f"{i}. {result['filename']}\n")
            f.write(f"置信度: {result['confidence']:.1f}%\n")
            f.write(f"内容:\n{result['text']}\n")
            f.write("-" * 60 + "\n\n")
    print(f"📝 文本结果: {txt_file}")
    
    print(f"\n✅ 所有图像处理完成!")

if __name__ == "__main__":
    process_all_images()
