
import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, random_split

# =========================
# Configuration
# =========================

IMAGE_WIDTH = 200
IMAGE_HEIGHT = 50
TEXT_LENGTH = 5

BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 0.001

DATASET_PATH = "dataset/images"
MODEL_PATH = "crnn_model.pth"

CHARACTERS = "0123456789abcdefghijklmnopqrstuvwxyz"

# Index 0 is reserved for the CTC blank token
CHAR_TO_IDX = {
    c: i + 1 for i, c in enumerate(CHARACTERS)
}

IDX_TO_CHAR = {
    i + 1: c for i, c in enumerate(CHARACTERS)
}

NUM_CLASSES = len(CHARACTERS) + 1

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


# =========================
# Dataset
# =========================

class TextDataset(Dataset):

    def __init__(self, directory):
        self.samples = []

        for path in sorted(Path(directory).iterdir()):
            if path.suffix.lower() not in [
                ".png", ".jpg", ".jpeg", ".bmp"
            ]:
                continue

            label = path.stem

            if len(label) != TEXT_LENGTH:
                continue

            if not all(c in CHAR_TO_IDX for c in label):
                continue

            self.samples.append((path, label))

        if len(self.samples) < 2:
            raise ValueError("Not enough valid images.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]

        with Image.open(path) as image:
            image = transform(image.convert("L"))

        target = torch.tensor(
            [CHAR_TO_IDX[c] for c in label],
            dtype=torch.long
        )

        return image, target, label


# =========================
# CRNN Model
# =========================

class CRNN(nn.Module):

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()

        self.cnn = nn.Sequential(
            # Input: B x 1 x 50 x 200

            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # B x 32 x 25 x 100

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # B x 64 x 12 x 50

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),

            # B x 128 x 6 x 50

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),

            # B x 256 x 3 x 50

            nn.AdaptiveAvgPool2d((1, 50))

            # B x 256 x 1 x 50
        )

        self.rnn = nn.LSTM(
            input_size=256,
            hidden_size=128,
            num_layers=2,
            bidirectional=True,
            dropout=0.2,
            batch_first=True
        )

        self.classifier = nn.Linear(
            256, num_classes
        )

    def forward(self, x):

        x = self.cnn(x)

        # B x 256 x 1 x 50 -> B x 256 x 50
        x = x.squeeze(2)

        # B x 256 x 50 -> B x 50 x 256
        x = x.permute(0, 2, 1)

        x, _ = self.rnn(x)

        # B x 50 x NUM_CLASSES
        x = self.classifier(x)

        # CTC expects T x B x C
        x = x.permute(1, 0, 2)

        return x.log_softmax(dim=2)


# =========================
# CTC Greedy Decoder
# =========================

def decode_predictions(output):

    predictions = output.argmax(dim=2)
    predictions = predictions.transpose(0, 1)

    results = []

    for sequence in predictions.cpu().tolist():

        text = []
        previous = 0

        for index in sequence:

            if index != 0 and index != previous:
                text.append(IDX_TO_CHAR[index])

            previous = index

        results.append("".join(text))

    return results


# =========================
# Training / Validation
# =========================

def run_epoch(model, loader, criterion, optimizer=None):

    training = optimizer is not None
    model.train(training)

    total_loss = 0
    total_correct = 0
    total_samples = 0

    progress = tqdm(
        loader,
        desc="Training" if training else "Validation"
    )

    with torch.set_grad_enabled(training):

        for images, targets, labels in progress:

            images = images.to(DEVICE)
            targets = targets.to(DEVICE)

            batch_size = images.size(0)

            if training:
                optimizer.zero_grad()

            outputs = model(images)

            input_lengths = torch.full(
                (batch_size,),
                outputs.size(0),
                dtype=torch.long
            )

            target_lengths = torch.full(
                (batch_size,),
                TEXT_LENGTH,
                dtype=torch.long
            )

            loss = criterion(
                outputs,
                targets,
                input_lengths,
                target_lengths
            )

            if training:
                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(), 5.0
                )

                optimizer.step()

            predictions = decode_predictions(
                outputs.detach()
            )

            total_correct += sum(
                pred == label
                for pred, label in zip(predictions, labels)
            )

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            progress.set_postfix(
                loss=f"{total_loss / total_samples:.4f}",
                acc=f"{total_correct / total_samples:.2%}"
            )

    return (
        total_loss / total_samples,
        total_correct / total_samples
    )


# =========================
# Main Training Function
# =========================

def main():

    torch.manual_seed(42)

    print(f"Device: {DEVICE}")

    dataset = TextDataset(DATASET_PATH)

    val_size = max(1, int(len(dataset) * 0.1))
    train_size = len(dataset) - val_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print(f"Training images: {train_size}")
    print(f"Validation images: {val_size}")

    model = CRNN().to(DEVICE)

    criterion = nn.CTCLoss(
        blank=0,
        zero_infinity=True
    )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    best_accuracy = -1.0

    for epoch in range(EPOCHS):

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_acc = run_epoch(
            model,
            val_loader,
            criterion
        )

        scheduler.step(val_loss)

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_acc:.2%}"
        )

        print(
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_acc:.2%}"
        )

        if val_acc > best_accuracy:

            best_accuracy = val_acc

            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

            print("Best model saved!")

    print(f"\nBest validation accuracy: {best_accuracy:.2%}")


if __name__ == "__main__":
    main()
