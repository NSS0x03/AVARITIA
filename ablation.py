"""Paired preprocessing ablation using the existing CRNN checkpoint."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from quality import measures, adaptive
from evaluate import calculate_metrics, edit_distance
from uncertainty import recognize_with_uncertainty


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-dir', type=Path, default=Path('test_dataset'))
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    if not args.test_dir.is_dir():
        parser.error(f'Missing held-out test folder: {args.test_dir}')
    rows = []
    for path in sorted(args.test_dir.iterdir()):
        if path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.bmp'} or len(path.stem) != 5:
            continue
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        label = path.stem
        m = measures(gray)
        clahe = lambda im: cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(im)
        variants = {
            'baseline': gray,
            'without_median': clahe(gray) if m['contrast'] < 35 else gray,
            'without_clahe': cv2.medianBlur(gray, 3) if m['noise_proxy'] > 4 else gray,
            'full_adaptive': adaptive(gray)[0],
        }
        for method, image in variants.items():
            result = recognize_with_uncertainty(image)
            prediction = result['text']
            rows.append(dict(file=path.name, method=method, label=label,
                             prediction=prediction, correct=int(prediction == label),
                             edit_distance=edit_distance(label, prediction), label_length=len(label),
                             changed=int(not np.array_equal(gray, image)), **result))
    if not rows:
        raise ValueError('No readable test images with five-character filename labels.')
    df = pd.DataFrame(rows)
    summary = []
    for method, group in df.groupby('method', sort=False):
        metrics, _ = calculate_metrics(group)
        summary.append(dict(method=method, changed_images=int(group.changed.sum()), **metrics))
    report = pd.DataFrame(summary)
    args.output.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output / 'ablation_predictions.csv', index=False)
    report.to_csv(args.output / 'ablation_metrics.csv', index=False)
    print(report[['method', 'samples', 'changed_images', 'accuracy', 'character_error_rate', 'roc_auc_entropy', 'ECE']].to_string(index=False))


if __name__ == '__main__':
    main()
