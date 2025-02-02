import fitz  # PyMuPDF2
import cv2
import io
from reportlab.pdfgen import canvas
from xml.etree import ElementTree as ET
import tempfile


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