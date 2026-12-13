
import torch
import torch.nn.functional as F
import numpy as np

from pathlib import Path
from PIL import Image

from train import (
    CRNN,
    transform,
    decode_predictions,
    CHAR_TO_IDX,
    DEVICE
)

MODEL_PATH = Path(__file__).parent / "crnn_model.pth"

model = CRNN().to(DEVICE)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()


def sequence_confidence(log_probs, text):

    targets = torch.tensor(
        [CHAR_TO_IDX[c] for c in text],
        dtype=torch.long,
        device=log_probs.device
    )

    input_lengths = torch.tensor(
        [log_probs.size(0)],
        dtype=torch.long
    )

    target_lengths = torch.tensor(
        [len(text)],
        dtype=torch.long
    )

    loss = F.ctc_loss(
        log_probs,
        targets,
        input_lengths,
        target_lengths,
        blank=0,
        reduction="sum",
        zero_infinity=False
    )

    return float(
        torch.exp(-loss).clamp(0, 1).item()
    )


def character_confidence(probabilities):

    scores, indices = probabilities.max(dim=-1)

    groups = []
    previous = 0

    for index, score in zip(
        indices.tolist(),
        scores.tolist()
    ):

        if index != 0:

            if index != previous:
                groups.append(score)
            else:
                groups[-1] = max(
                    groups[-1], score
                )

        previous = index

    return float(np.mean(groups)) if groups else 0.0


@torch.inference_mode()
def recognize_with_uncertainty(image):

    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)

    image = image.convert("L")

    tensor = transform(image)
    tensor = tensor.unsqueeze(0).to(DEVICE)

    log_probs = model(tensor)

    # Shape: T x C
    probabilities = log_probs[:, 0, :].exp()

    text = decode_predictions(log_probs)[0]

    # Shannon entropy at each time step
    entropy = -(
        probabilities * log_probs[:, 0, :]
    ).sum(dim=-1)

    mean_entropy = entropy.mean().item()

    normalized_entropy = (
        mean_entropy /
        np.log(probabilities.size(-1))
    )

    confidence = sequence_confidence(
        log_probs, text
    )

    char_confidence = character_confidence(
        probabilities
    )

    return {
        "text": text,
        "confidence": confidence,
        "character_confidence": char_confidence,
        "entropy": float(mean_entropy),
        "normalized_entropy": float(
            normalized_entropy
        ),
        "predicted_length": len(text),
        "valid_length": len(text) == 5
    }
