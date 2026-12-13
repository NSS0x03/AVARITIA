"""Validate and split a local, labeled document dataset."""
import csv, random
from pathlib import Path
import cv2

def main():
    root = Path(__file__).resolve().parent / 'dataset'
    with (root / 'labels.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 20:
        raise ValueError('Add at least 20 labeled document images first.')
    seen = set()
    for row in rows:
        p = (root / 'images' / row['image']).resolve()
        if not p.is_relative_to((root / 'images').resolve()) or p in seen:
            raise ValueError(f'Invalid or duplicate image: {p}')
        if not row['text'].strip() or cv2.imread(str(p), 0) is None:
            raise ValueError(f'Missing label or unreadable image: {p}')
        seen.add(p)
    random.Random(42).shuffle(rows)
    a, b = int(len(rows)*.7), int(len(rows)*.85)
    for name, subset in [('train', rows[:a]), ('val', rows[a:b]), ('test', rows[b:])]:
        with (root / f'{name}.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['image','text']); writer.writeheader()
            writer.writerows({k:r[k] for k in writer.fieldnames} for r in subset)
        print(name, len(subset))
if __name__ == '__main__': main()
