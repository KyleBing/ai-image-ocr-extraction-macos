import os
import json
import csv
from datetime import datetime
from typing import List, Dict
import pytesseract
from PIL import Image
import cv2
import numpy as np
from tqdm import tqdm
import re

class ChineseBlockOCR:
    """
    Optimized OCR using chinese_block configuration (PSM 4)
    Based on user feedback that chinese_block performs very well
    """
    
    def __init__(self, image_folder: str = "./images_all", output_folder: str = "./ocr_results"):
        self.image_folder = image_folder
        self.output_folder = output_folder
        self.supported_formats = ('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff', '.webp')
        self.results = []
        
        os.makedirs(output_folder, exist_ok=True)
        
        # Use chinese_block as primary configuration (PSM 4 - single column text)
        self.primary_config = '--oem 1 --psm 4 -c preserve_interword_spaces=1 -l chi_sim'
        # Backup configurations
        self.backup_configs = [
            '--oem 1 --psm 6 -c preserve_interword_spaces=1 -l chi_sim',  # standard
            '--oem 1 --psm 3 -c preserve_interword_spaces=1 -l chi_sim'   # careful
        ]
        
        print("🎯 中文块OCR系统 (Chinese Block OCR)")
        print("🎯 使用chinese_block配置 (PSM 4)")
        print("专门针对单列中文文本优化")
    
    def enhance_for_block_text(self, image_path: str) -> List[tuple]:
        """
        Image enhancement optimized for block text (PSM 4)
        """
        try:
            original = cv2.imread(image_path)
            if original is None:
                return [("原图", None)]
            
            enhanced_images = []
            
            # 1. Original image
            enhanced_images.append(("原图", original))
            
            # 2. Grayscale conversion
            gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
            enhanced_images.append(("灰度", gray))
            
            # 3. CLAHE enhancement (good for block text)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            clahe_enhanced = clahe.apply(gray)
            enhanced_images.append(("CLAHE增强", clahe_enhanced))
            
            # 4. Gaussian blur + threshold (smooth block text)
            blurred = cv2.GaussianBlur(gray, (3, 3), 0)
            _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            enhanced_images.append(("高斯+阈值", thresh))
            
            # 5. Morphological operations for clean blocks
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            enhanced_images.append(("形态学处理", morph))
            
            return enhanced_images
            
        except Exception as e:
            print(f"   ⚠️ 图像处理错误: {e}")
            return [("原图", cv2.imread(image_path))]
    
    def extract_with_block_config(self, image: np.ndarray, config: str, config_name: str) -> Dict:
        """
        Extract text using block-optimized configuration
        """
        try:
            if image is None:
                return {'text': '', 'confidence': 0, 'success': False, 'config': config_name}
            
            # Extract text using the configuration
            text = pytesseract.image_to_string(image, config=config)
            
            # Get confidence data
            try:
                data = pytesseract.image_to_data(image, config=config, output_type=pytesseract.Output.DICT)
                confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
                avg_confidence = sum(confidences) / len(confidences) if confidences else 0
            except:
                avg_confidence = 50
            
            # Clean the text
            cleaned_text = self.clean_block_text(text)
            
            return {
                'text': cleaned_text,
                'confidence': avg_confidence,
                'config': config_name,
                'success': bool(cleaned_text.strip())
            }
            
        except Exception as e:
            return {
                'text': '',
                'confidence': 0,
                'config': config_name,
                'success': False,
                'error': str(e)
            }
    
    def clean_block_text(self, text: str) -> str:
        """
        Clean text specifically for block OCR results
        """
        if not text:
            return text
        
        # Remove excessive whitespace but preserve structure
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            # Remove extra spaces but keep meaningful structure
            line = re.sub(r'\s+', ' ', line.strip())
            if line:  # Only keep non-empty lines
                cleaned_lines.append(line)
        
        # Join lines with appropriate spacing
        cleaned_text = '\n'.join(cleaned_lines)
        
        # Fix common Chinese punctuation issues
        replacements = {
            ' ，': '，',
            '， ': '，',
            ' 。': '。',
            '。 ': '。',
            ' ：': '：',
            '： ': '：',
            '女 ，': '女，',
            '男 ，': '男，',
            '年 ': '年',
            '月 ': '月',
            'CM ，': 'CM，',
            'KG ，': 'KG，',
        }
        
        for wrong, correct in replacements.items():
            cleaned_text = cleaned_text.replace(wrong, correct)
        
        return cleaned_text.strip()
    
    def process_single_image_block(self, image_path: str) -> Dict:
        """
        Process single image with block OCR approach
        """
        result = {
            'filename': os.path.basename(image_path),
            'filepath': image_path,
            'timestamp': datetime.now().isoformat(),
            'success': False,
            'best_result': {},
            'all_attempts': []
        }
        
        try:
            # Get enhanced images
            enhanced_images = self.enhance_for_block_text(image_path)
            
            all_results = []
            
            # Try primary config (chinese_block) with each enhancement
            for enhance_name, enhanced_img in enhanced_images:
                if enhanced_img is None:
                    continue
                
                # Primary: chinese_block (PSM 4)
                primary_result = self.extract_with_block_config(enhanced_img, self.primary_config, 'chinese_block')
                primary_result['enhancement'] = enhance_name
                all_results.append(primary_result)
                
                # Try backup configs only if primary fails
                if not primary_result['success']:
                    for i, backup_config in enumerate(self.backup_configs):
                        backup_result = self.extract_with_block_config(enhanced_img, backup_config, f'backup_{i+1}')
                        backup_result['enhancement'] = enhance_name
                        all_results.append(backup_result)
            
            # Find best result
            successful_results = [r for r in all_results if r['success'] and r['text'].strip()]
            
            if successful_results:
                # Score results with preference for chinese_block
                for res in successful_results:
                    score = res['confidence']
                    
                    # Bonus for chinese_block config
                    if res['config'] == 'chinese_block':
                        score += 20
                    
                    # Bonus for Chinese characters
                    chinese_chars = sum(1 for char in res['text'] if '\u4e00' <= char <= '\u9fff')
                    score += min(chinese_chars * 2, 50)
                    
                    # Bonus for structured content (newlines indicate good block detection)
                    if '\n' in res['text']:
                        score += 10
                    
                    # Bonus for meaningful patterns
                    if any(pattern in res['text'] for pattern in ['女', '男', '未婚', '已婚', '年', '月', 'CM', 'KG']):
                        score += 15
                    
                    res['final_score'] = score
                
                best_result = max(successful_results, key=lambda x: x['final_score'])
                result['best_result'] = best_result
                result['success'] = True
            else:
                result['best_result'] = {'text': '', 'confidence': 0, 'config': 'none'}
            
            result['all_attempts'] = all_results
            
        except Exception as e:
            result['error'] = str(e)
        
        return result
    
    def process_all_images_block(self) -> List[Dict]:
        """
        Process all images using block OCR
        """
        if not os.path.exists(self.image_folder):
            print(f"❌ 错误: 图像文件夹 '{self.image_folder}' 不存在")
            return []
        
        # Get all image files
        image_files = []
        for file in os.listdir(self.image_folder):
            if file.lower().endswith(self.supported_formats):
                image_files.append(os.path.join(self.image_folder, file))
        
        if not image_files:
            print(f"❌ 在 '{self.image_folder}' 中未找到图像文件")
            return []
        
        print(f"\n🚀 开始chinese_block OCR处理")
        print(f"📊 发现 {len(image_files)} 个图像文件")
        print("=" * 60)
        
        results = []
        successful_count = 0
        chinese_block_count = 0
        
        # Process with progress bar
        for image_path in tqdm(image_files, desc="Block OCR处理"):
            result = self.process_single_image_block(image_path)
            results.append(result)
            
            if result['success']:
                successful_count += 1
                if result['best_result']['config'] == 'chinese_block':
                    chinese_block_count += 1
                
                # Show first few successful results
                if successful_count <= 10:
                    best = result['best_result']
                    text_preview = best['text'][:100].replace('\n', ' ') + "..." if len(best['text']) > 100 else best['text'].replace('\n', ' ')
                    print(f"✅ {result['filename']} ({best['config']}): {text_preview}")
        
        self.results = results
        
        # Print detailed summary
        print(f"\n📊 Block OCR处理完成!")
        print(f"总图像数: {len(results)}")
        print(f"成功提取: {successful_count}")
        print(f"chinese_block成功: {chinese_block_count}")
        print(f"成功率: {successful_count/len(results)*100:.1f}%")
        print(f"chinese_block使用率: {chinese_block_count/successful_count*100:.1f}%" if successful_count > 0 else "chinese_block使用率: 0%")
        
        if successful_count > 0:
            avg_confidence = sum(r['best_result']['confidence'] for r in results if r['success']) / successful_count
            print(f"平均置信度: {avg_confidence:.1f}%")
        
        return results
    
    def save_block_results(self):
        """
        Save block OCR results in multiple formats
        """
        if not self.results:
            print("没有结果可以保存")
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 1. Detailed JSON
        json_file = os.path.join(self.output_folder, f"chinese_block_ocr_{timestamp}.json")
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)
        print(f"📄 详细结果: {json_file}")
        
        # 2. CSV summary
        csv_file = os.path.join(self.output_folder, f"chinese_block_summary_{timestamp}.csv")
        with open(csv_file, 'w', newline='', encoding='utf-8') as f:
            fieldnames = ['filename', 'success', 'config_used', 'enhancement_used', 'confidence', 'text_length', 'text']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for result in self.results:
                if result['success']:
                    best = result['best_result']
                    writer.writerow({
                        'filename': result['filename'],
                        'success': result['success'],
                        'config_used': best['config'],
                        'enhancement_used': best['enhancement'],
                        'confidence': best['confidence'],
                        'text_length': len(best['text']),
                        'text': best['text']
                    })
                else:
                    writer.writerow({
                        'filename': result['filename'],
                        'success': result['success'],
                        'config_used': 'none',
                        'enhancement_used': 'none',
                        'confidence': 0,
                        'text_length': 0,
                        'text': ''
                    })
        print(f"📊 CSV摘要: {csv_file}")
        
        # 3. Text only (structured)
        txt_file = os.path.join(self.output_folder, f"chinese_block_text_{timestamp}.txt")
        with open(txt_file, 'w', encoding='utf-8') as f:
            f.write(f"Chinese Block OCR 提取结果 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
            
            successful_results = [r for r in self.results if r['success']]
            for i, result in enumerate(successful_results, 1):
                best = result['best_result']
                f.write(f"{i}. {result['filename']}\n")
                f.write(f"配置: {best['config']} + {best['enhancement']}\n")
                f.write(f"置信度: {best['confidence']:.1f}%\n")
                f.write(f"内容:\n{best['text']}\n")
                f.write("-" * 60 + "\n\n")
        print(f"📝 文本结果: {txt_file}")

def main():
    """
    Main function for Chinese Block OCR
    """
    print("🎯 Chinese Block OCR 专项处理")
    print("🎯 CHINESE BLOCK OCR SPECIALIZED PROCESSING")
    print("使用PSM 4 (single column) 优化中文块文本识别")
    print("Using PSM 4 (single column) optimized for Chinese block text")
    print("-" * 60)
    
    # Initialize block OCR system
    ocr = ChineseBlockOCR(image_folder="./images", output_folder="./ocr_results")
    
    # Process all images
    results = ocr.process_all_images_block()
    
    # Save results
    if results:
        ocr.save_block_results()
        print(f"\n✅ Chinese Block OCR处理完成!")
        print(f"✅ Chinese Block OCR processing completed!")
    else:
        print("❌ 没有图像被成功处理")

if __name__ == "__main__":
    main()
