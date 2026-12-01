import zipfile
import re
import os

path = 'Тези на конф.Одеса.docx'
z = zipfile.ZipFile(path, 'r')
xml_data = z.read('word/document.xml').decode('utf-8')

with open('docx_document.xml', 'w', encoding='utf-8') as f:
    f.write(xml_data)

print(f'XML length: {len(xml_data)}')

# Extract text
text = re.sub(r'<[^>]+>', ' ', xml_data)
text = ' '.join(text.split())

with open('docx_text.txt', 'w', encoding='utf-8') as f:
    f.write(text)

print(f'Text length: {len(text)}')
print(f'Text preview: {text[:3000]}')

# Also check for images
media_files = [f for f in z.namelist() if f.startswith('word/media/')]
print(f'Media files: {media_files}')
