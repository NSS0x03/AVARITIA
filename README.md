# AVARITIA — Offline image processing research

Anas Lafi | Sakarya Uygulamalı Bilimler Üniversitesi | Görüntü İşleme

This course project studies adaptive preprocessing and uncertainty in offline text-image recognition. The saved results cover 150 held-out images, four conditions and four configurations. The prepared development manifests contain 482/104/104 images; the current training script uses an internal 90/10 split, so the original checkpoint split is not independently established.

## Setup and local demonstration

Use Python 3.10 or later in a virtual environment. From the repository root:

```sh
python -m pip install -r requirements.txt
python app.py
```

Open the local URL printed by Gradio. The Experiments tab displays archived CSV results. The checkpoint and results are included; the original dataset folders are not. Dependencies are inferred from imports and have not been runtime-tested together.

## Data and results

Source: https://www.kaggle.com/datasets/fournierp/captcha-version-2-images

The development CSV manifests and the independent evaluation filenames in `results/ablation_robustness_predictions.csv` have no filename overlap. The source images are not redistributed. Archived metrics and prediction records are provided for inspection. The experiments concern offline benchmark images, not live access-control services.

## Files

- `quality.py`: quality measures and adaptive preprocessing
- `train.py`, `uncertainty.py`: model and uncertainty implementation
- `evaluate.py`, `ablation.py`, `ablation_robustness.py`: evaluation code
- `app.py`: local Gradio interface
- `results/`: archived measurements and plots

Repository: https://github.com/NSS0x03/AVARITIA
