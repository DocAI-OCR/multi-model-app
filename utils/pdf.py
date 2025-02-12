import fitz  # PyMuPDF2
import cv2
import io
from reportlab.pdfgen import canvas
from xml.etree import ElementTree as ET
import tempfile
import os
from bs4 import BeautifulSoup
from reportlab.lib.colors import Color
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
import re
import pandas as pd


class PdfUtils:

    def create_pdf_with_selectable_text(image_dicts, output_pdf_path='output_selectable_text_pymupdf.pdf'):
        """
        Create a PDF with selectable text overlaid on images using PyMuPDF.
        
        :param image_dicts: List of dictionaries, each containing 'image' and 'bbox_text'
        :param output_pdf_path: Path to save the final output PDF
        """

        print(image_dicts)
        # Create a new PDF document
        pdf_document = fitz.open()
        # fitz.insert_font(fontname='helv', fontfile=None, fontbuffer=None, set_simple=False, encoding=TEXT_ENCODING_LATIN)
        # font = fitz.Font(fontfile="./GNUUnifont9FullHintInstrUCSUR.ttf")
        for img_dict in image_dicts:
            image = img_dict['image']
            bbox_text_list = img_dict['bbox_text']
            
            # Convert OpenCV image to a format PyMuPDF can use
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            height, width, _ = image_rgb.shape
            
            # Create a new PDF page with the same dimensions as the image
            page = pdf_document.new_page(width=width, height=height)
            
            # Insert the image into the PDF page
            image_bytes = cv2.imencode('.png', image_rgb)[1].tobytes()
            page.insert_image(fitz.Rect(0, 0, width, height), stream=image_bytes)
            
            # Add text for each bounding box and text pair
            for bbox_text in bbox_text_list:
                bbox = bbox_text['bbox']
                text = bbox_text['text']
                
                # Define the rectangle for the text
                text_rect = fitz.Rect(bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3])
                
                # font_name = fitz.Font(fontfile="./GNUUnifont9FullHintInstrUCSUR.ttf").name
                # Insert the text into the PDF page
                # page.insert_textbox(text_rect, text, fontsize=12, fontname="helv", align=fitz.TEXT_ALIGN_CENTER,render_mode=3)
                # page.insert_htmlbox(text_rect,text)
                page.insert_textbox(
                    text_rect,                           # Bounding box (tuple of coordinates)
                    text, 
                    fontname='IskoolaPota',
                    fontfile =r'D:\Academic\FYP\multi-model-app\utils\Iskoola Pota Regular.ttf',
                    fontsize=int(bbox[3]*0.85),                 
                    # color=(1, 1, 1, 0),             # Fully transparent (invisible text)
                    render_mode=3,                  # Invisible text (not displayed)
                    align=fitz.TEXT_ALIGN_JUSTIFY  ,    # Align text within the bounding box
                    # lineheight=500    
                )
        
        # # Save the PDF
        # pdf_document.save(output_pdf_path)
        # pdf_document.close()
        # print(f"PDF created at {output_pdf_path}")
        # --- Return PDF as a memory buffer (bytes) ---
        buffer = io.BytesIO()
        pdf_document.save(buffer)
        pdf_document.close()

        # Move the buffer's position to the beginning
        buffer.seek(0)

        # Return the buffer directly
        return buffer
    
    def generate_hocr_from_lines(line_data, page_bbox=(0, 0, 800, 1000)):
        # Start the basic hOCR structure
        hocr_content = f"""
            <html>
                <head><title>hOCR Output</title></head>
                <body>
            <div class="ocr_page" id="page_1" title="bbox {page_bbox[0]} {page_bbox[1]} {page_bbox[2]} {page_bbox[3]}">
        """

        # Iterate over the line data and add line information to hOCR
        for i, line in enumerate(line_data):
            text = line["text"]
            bbox = line["bbox"]  # (x, y, width, height) format
            
            # Convert to hOCR bbox format (x1, y1, x2, y2)
            x1, y1, width, height = bbox
            x2 = x1 + width
            y2 = y1 + height
            
            # Create an hOCR line entry
            hocr_content += f'''
        <span class="ocr_line" id="line_{i+1}" title="bbox {x1} {y1} {x2} {y2}">
            {text}
        </span><br/>
        '''

        # Close the hOCR structure
        hocr_content += "</div></body></html>"

        return hocr_content

    def create_pdf_with_selectable_text_hocr(image_dicts, output_pdf_path="output_pdf_path.pdf", ):
        
         for img_dict in image_dicts:
            img = img_dict['image']
            bbox_text_list = img_dict['bbox_text']
            img_height, img_width, _ = img.shape
            # Initialize PDF canvas
            c = canvas.Canvas(output_pdf_path, pagesize=(img_width, img_height))  # Set default page size (can be modified dynamically)

            
            # Get image dimensions (height, width)
            img_height, img_width, _ = img.shape

            # Adjust canvas size based on image
            c.setPageSize((img_width, img_height))
            
            # Save the image temporarily to overlay it on the PDF
            temp_img = "temp_image.png"
            cv2.imwrite(temp_img, img)
            
            # Draw the background image on the PDF
            c.drawImage(temp_img, 0, 0, width=img_width, height=img_height)

            # Parse the hOCR file (XML structure)
            hocr_content = PdfUtils.generate_hocr_from_lines(bbox_text_list,(0,0,img_width,img_height))
            print("hocr_content",hocr_content)

            # Step 2: Save the hOCR content to a temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".hocr") as temp_hocr_file:
                hocr_file_path = temp_hocr_file.name
                temp_hocr_file.write(hocr_content.encode('utf-8'))


            tree = ET.parse(hocr_file_path)
            root = tree.getroot()

            # Namespace handling (hOCR typically uses namespaces)
            ns = {'xhtml': 'http://www.w3.org/1999/xhtml'}

            # Extract and draw words on the PDF
            for word_element in root.findall(".//xhtml:span[@class='ocrx_word']", ns):
                # Get the bounding box and text
                title = word_element.attrib.get("title", "")
                bbox = [int(v) for v in title.split(";")[0].replace("bbox", "").strip().split()]
                text = word_element.text.strip() if word_element.text else ""

                # Transform bbox from image to PDF coordinates
                x1, y1, x2, y2 = bbox
                # Adjust Y-coordinates (PDF origin is bottom-left)
                y1, y2 = img_height - y1, img_height - y2

                # Draw the word on the PDF
                c.setFont("Helvetica", 8)
                c.drawString(x1, y2, text)

            # Finalize the PDF
            c.save()
            print(f"PDF saved as {output_pdf_path}")



    def df_to_hocr(df, page_images):
        """
        Convert a pytesseract DataFrame (from image_to_data) into an HOCR-formatted HTML string for multiple pages.

        Parameters:
            df (pd.DataFrame): DataFrame returned by pytesseract.image_to_data.
            page_images: List of OpenCV images (one per page) used to extract dimensions.


        Returns:
            str: HOCR-formatted HTML content for all pages.
        """
        hocr_lines = []
        hocr_lines.append("<html>")
        hocr_lines.append("<head>")
        hocr_lines.append("  <meta http-equiv='Content-Type' content='text/html; charset=utf-8'/>")
        hocr_lines.append("  <title>OCR output</title>")
        hocr_lines.append("  <style type='text/css'>")
        hocr_lines.append("    .ocr_page { position: relative; }")
        hocr_lines.append("    .ocr_line { position: absolute; }")
        hocr_lines.append("    .ocrx_word { position: absolute; }")
        hocr_lines.append("  </style>")
        hocr_lines.append("</head>")
        hocr_lines.append("<body>")
        
        # Iterate through the unique pages in the DataFrame
        for page_num in sorted(df['page_num'].unique()):
            page_height, page_width, _ = page_images[page_num-1].shape
            hocr_lines.append(
                f"<div class='ocr_page' id='page_{page_num}' "
                f"title='bbox 0 0 {page_width} {page_height}; ppageno {page_num - 1}'>"
            )
            
            # Filter DataFrame for this specific page and lines (level == 4)
            page_df = df[df['page_num'] == page_num]
            lines_df = page_df[page_df['level'] == 4]
            
            for _, line_row in lines_df.iterrows():
                # Bounding box for the line
                left, top = int(line_row['left']), int(line_row['top'])
                right, bottom = left + int(line_row['width']), top + int(line_row['height'])
                
                # Line ID
                line_id = f"line_{int(line_row['page_num'])}_{int(line_row['block_num'])}_{int(line_row['par_num'])}_{int(line_row['line_num'])}"
                hocr_lines.append(f"  <span class='ocr_line' id='{line_id}' title='bbox {left} {top} {right} {bottom}'>")
                
                # Find words within this line
                words_df = page_df[
                    (page_df['level'] == 5) & 
                    (page_df['block_num'] == line_row['block_num']) & 
                    (page_df['par_num'] == line_row['par_num']) & 
                    (page_df['line_num'] == line_row['line_num'])
                ]
                
                for _, word_row in words_df.iterrows():
                    w_left, w_top = int(word_row['left']), int(word_row['top'])
                    w_right, w_bottom = w_left + int(word_row['width']), w_top + int(word_row['height'])
                    w_conf = int(word_row['conf'])
                    w_text = str(word_row['text']).strip()
                    
                    word_id = f"word_{int(word_row['word_num'])}"
                    hocr_lines.append(
                        f"    <span class='ocrx_word' id='{word_id}' "
                        f"title='bbox {w_left} {w_top} {w_right} {w_bottom}; x_wconf {w_conf}'>{w_text}</span>"
                    )
                
                hocr_lines.append("  </span>")  # close ocr_line span
            
            hocr_lines.append("</div>")  # close ocr_page div
        
        hocr_lines.append("</body>")
        hocr_lines.append("</html>")
        
        return "\n".join(hocr_lines)
    

    def ocr_df_to_string(df: pd.DataFrame, output_file: str = "nvnvint_ocr_output.txt") -> None:
        """
        Converts a Tesseract OCR DataFrame into a structured text format with clear page separations 
        and saves the result to a text file.

        Parameters:
            df (pd.DataFrame): OCR DataFrame with columns: 'page_num', 'block_num', 'par_num', 'line_num', 'word_num', 'text'.
            output_file (str): Path to save the formatted OCR output.

        Returns:
            None (Saves output to the specified text file)
        """
        # Check if required columns exist
        required_columns = {'page_num', 'block_num', 'par_num', 'line_num', 'word_num', 'text'}
        if not required_columns.issubset(df.columns):
            raise ValueError(f"DataFrame must contain {required_columns}")

        # Remove empty or NaN text entries
        df = df.dropna(subset=['text'])
        df = df[df['text'].str.strip() != '']

        # Initialize output list
        output_lines = []

        # Group by page, block, paragraph, and line
        grouped = df.groupby(['page_num', 'block_num', 'par_num', 'line_num'])

        current_page = None

        for (page_num, block_num, par_num, line_num), group in grouped:
            if page_num != current_page:
                output_lines.append(f"\n--- Page {page_num} ---")  # Add page separator
                current_page = page_num
            
            # Join words into a single line
            line_text = ' '.join(group.sort_values("word_num")['text'])
            output_lines.append(line_text)
        print(output_lines)

        # Save to file
        with open(output_file, "w", encoding="utf-8") as f:
            f.write("\n".join(output_lines))

        print(f"OCR output saved to: {output_file}")
        return "\n".join(output_lines)



    def parse_hocr(hocr_content):
        soup = BeautifulSoup(hocr_content, 'html.parser')
        pages = []

        for page_div in soup.find_all('div', class_='ocr_page'):
            page_info = {'words': [], 'page_size': (1024, 768)}  # Default size

            title = page_div.get('title', '')
            bbox_match = re.search(r'bbox\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)', title)
            if bbox_match:
                bbox = [int(coord) for coord in bbox_match.groups()]
                page_info['page_size'] = (bbox[2], bbox[3])

            for word in page_div.find_all('span', class_='ocrx_word'):
                title = word.get('title', '')
                word_bbox_match = re.search(r'bbox\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)', title)
                if word_bbox_match:
                    coords = [int(c) for c in word_bbox_match.groups()]
                    word_text = word.get_text(strip=True)
                    page_info['words'].append((coords, word_text))

            pages.append(page_info)
        return pages


    def save_image_temp(image, page_num):
        # Save the image to a temporary file
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=f'_page_{page_num}.png')
        cv2.imwrite(temp_file.name, image)
        return temp_file.name


    def hocr_to_pdf(hocr_content, output_pdf_path, images=None):
        font_path = './utils/Iskoola Pota Regular.ttf'
        pdfmetrics.registerFont(TTFont('iskoolapota', font_path))

        pages = PdfUtils.parse_hocr(hocr_content)
        c = canvas.Canvas(output_pdf_path)
        for page_num, page in enumerate(pages):
            width, height = page['page_size']
            c.setPageSize((width, height))

            # Handle image
            if images and page_num < len(images):
                temp_image_path = PdfUtils.save_image_temp(images[page_num], page_num)
                c.drawImage(temp_image_path, 0, 0, width=width, height=height)
                os.remove(temp_image_path)  # Clean up after use

            # Draw each word in the correct position
            for (left, top, right, bottom), word_text in page['words']:
                font_size = bottom - top
                c.setFont("iskoolapota", font_size)
                c.drawString(left, height - bottom, word_text)
                c.setFillAlpha(0)

            c.showPage()

        c.save()


# # Example usage
# hocr_file_path = "path/to/your/multipage.hocr"
# output_pdf_path = "output.pdf"
# page_images = ["page_1.png", "page_2.png", "page_3.png"]  # Optional images for each page

# hocr_to_pdf(hocr_file_path, output_pdf_path, page_images)




# Example usage
if __name__ == "__main__":
    # Example list of dictionaries
    image_dicts = [
        {
            'image': cv2.imread('../test/test_images/page_0.jpg'),  # Load an image using OpenCV
            'bbox_text': [
                {'bbox': {'x': 50, 'y': 50, 'width': 700, 'height': 50}, 'text': 'He'},
                {'bbox': {'x': 100, 'y': 500, 'width': 1000, 'height': 100}, 'text': 'චෝදනා චෝදනා'}
            ]
        },
        {
            'image': cv2.imread('../test/test_images/page_1.jpg'),
            'bbox_text': [
                {'bbox': {'x': 100, 'y': 100, 'width': 300, 'height': 150}, 'text': 'OpenCV + PDF'},
                {'bbox': {'x': 200, 'y': 200, 'width': 100, 'height': 50}, 'text': 'Text here'}
            ]
        }
    ]
    
    # Output PDF path
    output_pdf_path = 'output_selectable_text_pymupdf.pdf'
    
    # Create the PDF
    PdfUtils.create_pdf_with_selectable_text(image_dicts, output_pdf_path)