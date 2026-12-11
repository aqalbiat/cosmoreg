"""Optional PDF content/bounds check and previews (requires PyMuPDF and Pillow)."""
from pathlib import Path
import json
import sys

here = Path(__file__).resolve().parent
if (here / '.tools').is_dir():
    sys.path.insert(0, str(here / '.tools'))
import pymupdf
from PIL import Image, ImageDraw

document = pymupdf.open(here / 'report.pdf')
preview = here / 'build/preview'
preview.mkdir(parents=True, exist_ok=True)
outside, empty, thumbs = [], [], []
for index, page in enumerate(document):
    if len(page.get_text().strip()) < 100:
        empty.append(index + 1)
    for block in page.get_text('dict')['blocks']:
        if not page.rect.contains(pymupdf.Rect(block['bbox'])):
            outside.append(dict(page=index+1, bbox=block['bbox']))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(1, 1))
    im = Image.frombytes('RGB', [pix.width, pix.height], pix.samples)
    im.save(preview / f'page-{index+1}.png')
    im.thumbnail((306, 396))
    card = Image.new('RGB', (326,426), '#dddddd')
    card.paste(im,(10,20))
    ImageDraw.Draw(card).text((10,5), f'Page {index+1}', fill='black')
    thumbs.append(card)
sheet = Image.new('RGB', (326*4,426*((len(thumbs)+3)//4)), 'white')
for i, thumb in enumerate(thumbs):
    sheet.paste(thumb, ((i%4)*326,(i//4)*426))
sheet.save(preview / 'contact_sheet.png')
result = dict(passed=not (outside or empty), pages=len(document), empty_pages=empty, outside_page=outside,
              external_links=sorted({link['uri'] for page in document for link in page.get_links() if 'uri' in link}))
(here / 'pdf_inspection.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))
raise SystemExit(0 if result['passed'] else 1)
