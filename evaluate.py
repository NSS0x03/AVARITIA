
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from tqdm import tqdm
from scipy.stats import pearsonr, spearmanr

from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    brier_score_loss,
    log_loss
)

from quality import adaptive
from uncertainty import recognize_with_uncertainty

TEST_PATH = Path("test_dataset")
RESULT_PATH = Path("results")

RESULT_PATH.mkdir(exist_ok=True)

N_BINS = 10


# =========================
# Character Error Rate
# =========================

def edit_distance(a, b):

    dp = list(range(len(b) + 1))

    for i, ca in enumerate(a, 1):

        row = [i]

        for j, cb in enumerate(b, 1):

            row.append(min(
                row[j - 1] + 1,
                dp[j] + 1,
                dp[j - 1] + (ca != cb)
            ))

        dp = row

    return dp[-1]


# =========================
# Correlation
# =========================

def safe_correlation(x, y, method):

    x = np.asarray(x)
    y = np.asarray(y)

    if len(x) < 2:
        return np.nan

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan

    if method == "pearson":
        return float(pearsonr(x, y)[0])

    return float(spearmanr(x, y)[0])


# =========================
# Calibration metrics
# =========================

def calibration_metrics(confidence, correct):

    confidence = np.asarray(confidence)
    correct = np.asarray(correct)

    edges = np.linspace(0, 1, N_BINS + 1)

    bin_ids = np.digitize(
        confidence,
        edges[1:-1]
    )

    ece = 0.0
    mce = 0.0
    bins = []

    for i in range(N_BINS):

        mask = bin_ids == i
        count = int(mask.sum())

        if count == 0:
            continue

        accuracy = correct[mask].mean()
        avg_conf = confidence[mask].mean()

        gap = abs(accuracy - avg_conf)

        ece += gap * count / len(correct)
        mce = max(mce, gap)

        bins.append({
            "bin": i,
            "confidence": avg_conf,
            "accuracy": accuracy,
            "count": count
        })

    return ece, mce, pd.DataFrame(bins)


# =========================
# Calculate all metrics
# =========================

def calculate_metrics(df):

    confidence = df["confidence"].to_numpy()
    entropy = df["entropy"].to_numpy()

    correct = df["correct"].to_numpy()
    error = 1 - correct

    ece, mce, bins = calibration_metrics(
        confidence, correct
    )

    # Higher score must indicate higher error risk
    if len(np.unique(error)) == 2:

        auc_confidence = roc_auc_score(
            error, 1 - confidence
        )

        auc_entropy = roc_auc_score(
            error, entropy
        )

    else:
        auc_confidence = np.nan
        auc_entropy = np.nan

    metrics = {
        "samples": len(df),

        "accuracy": correct.mean(),

        "character_error_rate": (
            df["edit_distance"].sum() /
            df["label_length"].sum()
        ),

        "mean_confidence": confidence.mean(),

        "mean_character_confidence": (
            df["character_confidence"].mean()
        ),

        "mean_entropy": entropy.mean(),

        "mean_normalized_entropy": (
            df["normalized_entropy"].mean()
        ),

        "confidence_error_pearson":
            safe_correlation(
                confidence, error, "pearson"
            ),

        "confidence_error_spearman":
            safe_correlation(
                confidence, error, "spearman"
            ),

        "entropy_error_pearson":
            safe_correlation(
                entropy, error, "pearson"
            ),

        "entropy_error_spearman":
            safe_correlation(
                entropy, error, "spearman"
            ),

        "roc_auc_confidence": auc_confidence,

        "roc_auc_entropy": auc_entropy,

        "ECE": ece,

        "MCE": mce,

        "brier_score": brier_score_loss(
            correct, confidence
        ),

        "NLL_correctness": log_loss(
            correct,
            np.clip(confidence, 1e-7, 1 - 1e-7),
            labels=[0, 1]
        )
    }

    return metrics, bins


# =========================
# Evaluate images
# =========================

def evaluate():

    rows = []

    paths = [
        p for p in sorted(TEST_PATH.iterdir())
        if p.suffix.lower() in (
            ".png", ".jpg", ".jpeg", ".bmp"
        )
    ]

    for path in tqdm(paths):

        label = path.stem

        if len(label) != 5:
            continue

        gray = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE
        )

        if gray is None:
            continue

        enhanced, steps = adaptive(gray.copy())

        for method, image in [
            ("before", gray),
            ("after", enhanced)
        ]:

            result = recognize_with_uncertainty(
                image
            )

            prediction = result["text"]

            rows.append({
                "file": path.name,
                "method": method,
                "label": label,
                "prediction": prediction,

                "correct": int(
                    prediction == label
                ),

                "edit_distance": edit_distance(
                    prediction, label
                ),

                "label_length": len(label),

                **result
            })

    if not rows:
        raise ValueError(
            "No valid test images found."
        )

    df = pd.DataFrame(rows)

    df.to_csv(
        RESULT_PATH / "predictions.csv",
        index=False
    )

    return df


# =========================
# Generate graphs
# =========================

def plot_results(df):

    # 1. ROC curves
    plt.figure(figsize=(8, 6))

    for method, group in df.groupby("method"):

        error = 1 - group["correct"]

        if error.nunique() < 2:
            continue

        for name, score in [
            ("Confidence", 1 - group["confidence"]),
            ("Entropy", group["entropy"])
        ]:

            fpr, tpr, _ = roc_curve(
                error, score
            )

            auc = roc_auc_score(error, score)

            plt.plot(
                fpr, tpr,
                label=f"{method} {name}: {auc:.3f}"
            )

    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("OCR Error Detection ROC")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULT_PATH / "roc_curve.png",
        dpi=300
    )

    plt.close()

    # 2. Reliability diagram
    plt.figure(figsize=(8, 6))

    plt.plot(
        [0, 1], [0, 1],
        "--",
        label="Perfect calibration"
    )

    for method, group in df.groupby("method"):

        ece, _, bins = calibration_metrics(
            group["confidence"],
            group["correct"]
        )

        plt.plot(
            bins["confidence"],
            bins["accuracy"],
            marker="o",
            label=f"{method}: ECE={ece:.3f}"
        )

    plt.xlabel("Mean predicted confidence")
    plt.ylabel("Observed accuracy")
    plt.title("Reliability Diagram")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULT_PATH / "calibration.png",
        dpi=300
    )

    plt.close()

    # 3. Confidence distributions
    # 4. Entropy distributions

    for metric in ["confidence", "entropy"]:

        plt.figure(figsize=(8, 6))

        for method, group in df.groupby("method"):

            for correct in [0, 1]:

                values = group[
                    group["correct"] == correct
                ][metric]

                if len(values) == 0:
                    continue

                status = (
                    "Correct" if correct else "Error"
                )

                plt.hist(
                    values,
                    bins=20,
                    alpha=0.4,
                    density=True,
                    label=f"{method} {status}"
                )

        plt.xlabel(metric.capitalize())
        plt.ylabel("Density")
        plt.title(f"{metric.capitalize()} Distribution")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            RESULT_PATH / f"{metric}_distribution.png",
            dpi=300
        )

        plt.close()


# =========================
# Main
# =========================

if __name__ == "__main__":

    df = evaluate()

    summary = {}

    for method, group in df.groupby("method"):

        metrics, bins = calculate_metrics(group)

        summary[method] = metrics

        bins.to_csv(
            RESULT_PATH / f"calibration_{method}.csv",
            index=False
        )

    report = pd.DataFrame(summary)

    report = report.reindex(
        columns=["before", "after"]
    )

    report["difference"] = (
        report["after"] - report["before"]
    )

    report.to_csv(
        RESULT_PATH / "metrics.csv"
    )

    print(report.round(4).to_string())

    plot_results(df)

    print("\nResults saved to:", RESULT_PATH)
