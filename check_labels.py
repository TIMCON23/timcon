import requests
import json

url = 'https://raw.githubusercontent.com/numenta/NAB/master/labels/combined_labels.json'
r = requests.get(url)
print(f'Status: {r.status_code}')
print(f'Text length: {len(r.text)}')
labels = json.loads(r.text)
print(f'Total datasets with labels: {len(labels)}')
for key in sorted(labels.keys()):
    if 'machine_temperature' in key.lower():
        print(f'  {key}: {labels[key]}')
