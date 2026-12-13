
import sys
import torch
from PIL import Image

from train import (
    CRNN,
    transform,
    decode_predictions,
    DEVICE,
    MODEL_PATH
)

model = CRNN().to(DEVICE)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()


def predict(image_path):

    with Image.open(image_path) as image:
        image = transform(image.convert("L"))

    image = image.unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        output = model(image)

    return decode_predictions(output)[0]


if __name__ == "__main__":

    if len(sys.argv) != 2:
        print("Usage: python predict.py image.png")
        sys.exit(1)

    text = predict(sys.argv[1])

    print("Predicted text:", text)
