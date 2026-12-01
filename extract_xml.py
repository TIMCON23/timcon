import zipfile
import re

z = zipfile.ZipFile('Тези на конф.Одеса.docx', 'r')
xml_data = z.read('word/document.xml').decode('utf-8')

# Save full XML for inspection
with open('docx_full.xml', 'w', encoding='utf-8') as f:
    f.write(xml_data)

# Find formula-related content
texts = re.findall(r'<w:t[^>]*>(.*?)</w:t>', xml_data)
print(f'Total text elements: {len(texts)}')

# Print all texts
for i, t in enumerate(texts):
    if t.strip():
        print(f'[{i}] {t}')
