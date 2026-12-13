# AVARITIA — Adaptive Image Preprocessing and Uncertainty Analysis

**Author:** Anas Lafi  
**Institution:** Sakarya Uygulamalı Bilimler Üniversitesi  
**Course:** Görüntü İşleme (Image Processing)

## 1. Overview

AVARITIA is an offline image-processing research project investigating image quality, adaptive preprocessing, text recognition and predictive uncertainty. The repository preserves source code, model weights, experimental records and visualizations. Its scope is academic analysis of archived benchmark images, not automated interaction with live access-control services.

## 2. Research objectives

- Examine image quality using contrast, sharpness and noise indicators.
- Study the relationship between preprocessing and recognition performance.
- Assess whether confidence and entropy reflect prediction correctness.
- Evaluate probability calibration and the effects of image degradation.
- Compare preprocessing components through ablation studies.

## 3. Installation for archived-results analysis

The following procedure creates an isolated Python environment for inspecting the saved experimental results. Python 3.10 or 3.11 is suggested; the exact original environment is not recorded. Git is optional if the repository is downloaded as a ZIP.

1. Open the repository on GitHub and select **Code → Download ZIP**.
2. Extract the archive and open a terminal in the directory containing `requirements.txt` and `results/`.
3. Create a virtual environment:

   ```sh
   python -m venv .venv
   ```

4. Activate it on Windows PowerShell:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   On Linux or macOS:

   ```sh
   source .venv/bin/activate
   ```

5. Install the libraries needed for archived-results analysis:

   ```sh
   python -m pip install --upgrade pip
   python -m pip install pandas matplotlib
   ```

6. Verify access to the archived metrics:

   ```sh
   python -c "import pandas as pd; print(pd.read_csv('results/metrics.csv').to_string(index=False))"
   ```

   The output should contain the before/after measurements, including accuracy, character error rate and calibration metrics. PNG figures in `results/` can be opened directly without Python.

7. Record the installed environment for subsequent analysis:

   ```sh
   python -m pip freeze > analysis-environment.txt
   ```

The full source dependency manifest is retained in `requirements.txt`. The analysis-only environment above does not require a GPU, model execution or original images. The commands are documented but have not been tested in a fresh environment.

## 4. Repository structure

| File or directory | Purpose |
| --- | --- |
| `README.md` | Research documentation |
| `requirements.txt` | Source-code dependency manifest |
| `quality.py` | Image-quality measures and preprocessing |
| `prepare_dataset.py` | Local labeled-document dataset validation and splitting |
| `train.py` | CRNN model and training implementation |
| `predict.py` | Recognition implementation |
| `uncertainty.py` | Confidence and entropy analysis |
| `evaluate.py` | Evaluation and calibration analysis |
| `experiment.py`, `quality_experiment.py` | Image-quality experiments |
| `ablation.py`, `ablation_robustness.py` | Comparative experimental implementations |
| `app.py` | Gradio research interface |
| `crnn_model.pth` | Archived model checkpoint |
| `labels.csv`, `train.csv`, `val.csv`, `test.csv` | Development dataset manifests |
| `results/` | Archived experimental tables and figures |

## 5. Dataset and experimental design

### 5.1 Dataset overview

The study uses *CAPTCHA Version 2 Images* by Fournierp, a publicly referenced Kaggle benchmark for text-image research. The article accounts for 1,070 images in total. The evaluation reference strings contain five characters.

### 5.2 Dataset distribution

| Subset | Images | Percentage of total |
| --- | ---: | ---: |
| Training manifest | 482 | 45.05% |
| Validation manifest | 104 | 9.72% |
| Test manifest | 104 | 9.72% |
| Independent evaluation | 150 | 14.02% |
| Unused | 230 | 21.50% |
| **Total** | **1,070** | **100%** |

The development subset contains 690 images. The independent evaluation subset contains 150 distinct images outside that development subset, giving 840 documented research images. Percentages are rounded independently.

### 5.3 Experimental design

The article compares four image conditions (clean, low contrast, noise and combined degradation) and four preprocessing configurations using a fixed model. The 2,400 evaluations represent repeated observations of 150 images, not 2,400 independent samples. The separate image-quality table contains 100 observations and should not be added to the dataset total.

### 5.4 Data availability and limitations

The original images are not redistributed in this repository. The dataset is identified in reference [1] and Section 10 of the accompanying article. Archived manifests and experimental records support offline analysis. The external dataset's current availability and license have not been independently verified.

The current training implementation uses an internal 90/10 split, whereas the archived development manifests reflect an approximately 70/15/15 split. Without the original training logs, the exact partition used to produce the saved checkpoint cannot be established. Independence from the documented development subset does not independently establish independence from the checkpoint's actual training data.

## 6. Methodology

### 6.1 Image-quality assessment

The implementation measures global intensity contrast, sharpness using Laplacian variance, and a residual-based noise proxy. The noise proxy is an indirect indicator rather than a direct measurement of sensor noise. BRISQUE is not implemented.

### 6.2 Adaptive preprocessing

The study considers median filtering and contrast-limited adaptive histogram equalization (CLAHE). These methods are investigated in relation to measured image quality. The archived results allow comparison of original and processed observations without executing recognition software.

### 6.3 Recognition architecture

The research implementation uses a convolutional recurrent neural network (CRNN). Convolutional layers extract visual features, recurrent layers represent sequential context, and connectionist temporal classification (CTC) supports sequence learning without explicit character-level alignment.

### 6.4 Uncertainty and calibration

Confidence describes the model's estimated certainty, while Shannon entropy describes uncertainty in its probability distribution. Neither is a guarantee of correctness. Pearson and Spearman correlations examine relationships between uncertainty and error. ROC-AUC measures discrimination; expected calibration error (ECE), maximum calibration error (MCE), Brier score and negative log-likelihood (NLL) characterize probabilistic reliability.

### 6.5 Comparative evaluation

The archived studies compare four preprocessing configurations under four image conditions. The ablation and robustness tables preserve the corresponding measurements. Exact-match accuracy measures the proportion of fully correct predictions. Character error rate (CER) measures edit errors relative to reference character count.

## 7. Reproducing the archived analysis

Open the following files in a spreadsheet application or load them with pandas:

| File | Contents |
| --- | --- |
| `results/metrics.csv` | Before/after summary metrics |
| `results/observations.csv` | Per-observation correctness and uncertainty |
| `results/quality.csv` | Image-quality observations |
| `results/ablation_metrics.csv` | Component comparison |
| `results/ablation_robustness_metrics.csv` | Condition-wise component comparison |
| `results/calibration_before.csv`, `results/calibration_after.csv` | Calibration summaries |
| `results/*.png` | Archived plots and examples |

For example, regenerate a descriptive accuracy comparison from the saved summary table:

```python
import pandas as pd
import matplotlib.pyplot as plt

metrics = pd.read_csv('results/metrics.csv', index_col=0)
metrics.loc['accuracy', ['before', 'after']].plot.bar(rot=0)
plt.ylabel('Exact-match accuracy')
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig('archived_accuracy.png', dpi=150)
```

Save this example as `inspect_results.py` in the repository root and run `python inspect_results.py`. It creates a new figure without modifying the archived measurements.

## 8. Archived findings

The final article reports the following baseline and full-adaptive results (percentages):

| Image condition | Baseline accuracy | Adaptive accuracy | Baseline CER | Adaptive CER |
| --- | ---: | ---: | ---: | ---: |
| Clean | 18.67 | 18.67 | 17.33 | 17.33 |
| Low contrast | 0.00 | 0.00 | 95.73 | 95.20 |
| Noise | 0.00 | 12.00 | 21.07 | 20.13 |
| Combined | 0.00 | 0.00 | 96.00 | 92.67 |

Source: accompanying article, Table 1. The results show condition-dependent effects rather than general recognition effectiveness. Clean-image accuracy remains limited, and low-contrast and combined conditions yield no exact matches. Entropy-based ROC-AUC is below 0.5 where defined; the study does not establish reliable error discrimination or generalization to other datasets.

## 9. Reproducibility limitations

- Original image directories are absent from the archive and excluded by `.gitignore`.
- The original checkpoint training split is not independently verified.
- The development manifests and current training implementation use different splitting procedures.
- Exact original dependency versions and hardware details are not recorded.
- Archived-result inspection is distinct from independently rerunning the original experiments.
- The final article was reviewed for dataset counts and reported results; the original experiments have not been independently rerun.
- The study uses one saved model and one severity per degradation type; statistical significance is not established.

## 10. Data and code availability

Repository: https://github.com/NSS0x03/AVARITIA

The supplied archive contains research source code, dataset manifests, model weights and archived results. Original images are not included. Public availability of these files should be verified after uploading the archive contents to GitHub.

## 11. Citation and license

When referencing this project, cite Anas Lafi, *CRNN-CTC Based CAPTCHA Recognition with Adaptive Image Preprocessing and Uncertainty Analysis*, and the repository revision. The dataset reference is Fournierp, *CAPTCHA Version 2 Images*, Kaggle. No publication identifier or license file was supplied; these should be added when established by the author.
