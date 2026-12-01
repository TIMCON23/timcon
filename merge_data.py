from pathlib import Path
import csv
import re
from datetime import datetime

root = Path(__file__).resolve().parent
data_dir = root / 'data'
files = sorted(data_dir.glob('*.txt'))

merged_lines = []
records = {}

for file in files:
    text = file.read_text(encoding='utf-8', errors='replace')
    merged_lines.extend(line.rstrip('\n') for line in text.splitlines() if line.strip())

    current_ts = None
    current_row = None

    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue

        match = re.match(r'^"(?P<dt>\d{2}\.\d{2}\.\d{4} \d{1,2}:\d{2}:\d{2})",(?P<rest>.*)$', s)
        if match:
            current_ts = match.group('dt')
            current_row = records.setdefault(current_ts, {'timestamp': current_ts})
            payload = match.group('rest')
        else:
            payload = s

        if current_ts is None:
            continue

        if 'temp:' in payload:
            v = re.search(r'temp:\s*([0-9]+(?:\.[0-9]+)?)oC', payload)
            if v:
                current_row['temp_c'] = float(v.group(1))
        if 'hum:' in payload:
            v = re.search(r'hum:\s*([0-9]+(?:\.[0-9]+)?)%RH', payload)
            if v:
                current_row['humidity_pct'] = float(v.group(1))
        if 'pres:' in payload:
            v = re.search(r'pres:\s*([0-9]+(?:\.[0-9]+)?)mm', payload)
            if v:
                current_row['pressure_mmHg'] = float(v.group(1))
        if 'GAZ Mehtan:' in payload:
            v = re.search(r'GAZ Mehtan:\s*([0-9]+(?:\.[0-9]+)?)ppm', payload)
            if v:
                current_row['gas_ppm'] = float(v.group(1))
        if 'Temp Rele6:' in payload:
            v = re.search(r'Temp Rele6:\s*([0-9]+(?:\.[0-9]+)?)oC', payload)
            if v:
                current_row['temp_rele6_c'] = float(v.group(1))

# Write merged text
merged_path = data_dir / 'merged_data.txt'
merged_path.write_text('\n'.join(merged_lines) + ('\n' if merged_lines else ''), encoding='utf-8')

# Build clean CSV
header = ['timestamp', 'temp_c', 'humidity_pct', 'pressure_mmHg', 'gas_ppm', 'temp_rele6_c']
rows = []
for ts, row in records.items():
    if all(key in row for key in ['temp_c', 'humidity_pct', 'pressure_mmHg', 'gas_ppm', 'temp_rele6_c']):
        rows.append([
            row['timestamp'],
            row['temp_c'],
            row['humidity_pct'],
            row['pressure_mmHg'],
            row['gas_ppm'],
            row['temp_rele6_c'],
        ])

rows.sort(key=lambda item: datetime.strptime(item[0], '%d.%m.%Y %H:%M:%S'))

csv_path = data_dir / 'clean_data.csv'
with csv_path.open('w', newline='', encoding='utf-8') as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(header)
    writer.writerows(rows)

root_csv_path = root / 'data_clean.csv'
with root_csv_path.open('w', newline='', encoding='utf-8') as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(header)
    writer.writerows(rows)

print(f'Processed files: {len(files)}')
print(f'Merged lines: {len(merged_lines)}')
print(f'Clean rows: {len(rows)}')
print(f'Created: {merged_path}')
print(f'Created: {csv_path}')
print(f'Created: {root_csv_path}')
