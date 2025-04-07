from dotenv import load_dotenv
import io
import os
import re
from bidi.algorithm import get_display
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
from lxml import etree, html

load_dotenv()
default_dpi = int(os.getenv("DPI"))
class HocrHelper:
    
    def b_cal(a, x):
        return x * a[0] + a[1]

    def load_font():
        with open("./utils/Iskoola Pota Regular.ttf", "rb") as f:
            font_bytes = f.read()

        ttf = io.BytesIO(font_bytes) 
        setattr(ttf, "name", "(Iskoola_Pota.ttf)")
        pdfmetrics.registerFont(TTFont('Iskoola_Pota', ttf))

    def hocr_to_pdf(page_hocrs_list, page_images, output_pdf_path):
        if len(page_images) == 0:
            raise ValueError("Page image list is empty")
        HocrHelper.load_font()
        pdf = Canvas(output_pdf_path, pageCompression=1)
        dpi = default_dpi
        for image,page_hocr in zip(page_images,page_hocrs_list):
            w, h = image.size
            try:
                dpi = image.info['dpi'][0]
            except:
                pass
            width = w * 72 / dpi
            height = h * 72 / dpi
            pdf.setPageSize((width, height))
            pdf.drawImage(ImageReader(image), 0, 0, width=width, height=height)
            HocrHelper.add_invisible_text_layer(pdf, image, page_hocr, height, dpi)
            pdf.showPage()
        pdf.save()


    def add_invisible_text_layer(pdf, image, page_hocr, height, dpi=default_dpi):
        p1 = re.compile(r'bbox((\s+\d+){4})')
        p2 = re.compile(r'baseline((\s+[\d\.\-]+){2})')
        hocr = etree.fromstring(page_hocr.encode('utf-8'), html.XHTMLParser())
        for line in hocr.xpath('//*[@class="ocr_line"]'):
            linebox = p1.search(line.attrib['title']).group(1).split()
            try:
                baseline = p2.search(line.attrib['title']).group(1).split()
            except AttributeError:
                baseline = [0, 0]
            linebox = [float(i) for i in linebox]
            baseline = [float(i) for i in baseline]
            xpath_elements = './/*[@class="ocrx_word"]'
            if (not (line.xpath('boolean(' + xpath_elements + ')'))):
                xpath_elements = '.'
            for word in line.xpath(xpath_elements):
                rawtext = word.text_content().strip()
                if rawtext == '':
                    continue
                font_width = pdf.stringWidth(rawtext, 'Iskoola_Pota', 8)
                if font_width <= 0:
                    continue
                box = p1.search(word.attrib['title']).group(1).split()
                box = [float(i) for i in box]
                b = HocrHelper.b_cal(baseline,
                            (box[0] + box[2]) / 2 - linebox[0]) + linebox[3]
                text = pdf.beginText()
                text.setTextRenderMode(3) 
                text.setFont('Iskoola_Pota', 8)
                text.setTextOrigin(box[0] * 72 / dpi, height - b * 72 / dpi)
                box_width = (box[2] - box[0]) * 72 / dpi
                text.setHorizScale(100.0 * box_width / font_width)
                rawtext = get_display(rawtext)
                text.textLine(rawtext)
                pdf.drawText(text)



