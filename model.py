import argparse
import warnings
from pathlib import Path

import joblib
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

IMAGE_SIZE = (64, 64)
DEFAULT_METADATA_SHIFT = 0.05
DEFAULT_GENETICS_LR_SHIFT = 0.10


def build_transform():
    """Return the image preprocessing pipeline expected by SkinCancerCNN."""
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
    ])


def _apply_risk_shift(probs, shift):
    """Shift probability mass from benign (0) to malignant (1) and renormalize."""
    adjusted = probs.clone()
    adjusted[0, 0] = adjusted[0, 0] - shift
    adjusted[0, 1] = adjusted[0, 1] + shift
    adjusted = torch.clamp(adjusted, min=0.0, max=1.0)
    row_sum = adjusted[0].sum()
    if row_sum > 0:
        adjusted[0] = adjusted[0] / row_sum
    return adjusted


def _has_value(value):
    return value is not None and value != '' and value != 'empty'


class SkinCancerCNN(nn.Module):
    """Two-layer CNN for binary skin lesion classification with optional metadata fusion."""

    def __init__(self, num_classes=2, lr_model=None, lr_path=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(in_features=16 * 16 * 32, out_features=128)
        self.fc2 = nn.Linear(in_features=128, out_features=num_classes)

        if lr_model is not None:
            self.lr = lr_model
        elif lr_path is not None:
            self.lr = joblib.load(filename=str(lr_path))
        else:
            self.lr = None

    def _predict_metadata_proba(self, age, sex, location):
        features = [[float(age), int(sex), int(location)]]
        with warnings.catch_warnings():
            warnings.filterwarnings(
                'ignore',
                message='X does not have valid feature names',
                category=UserWarning,
            )
            return self.lr.predict_proba(features).copy()

    def forward(
        self,
        x,
        genetics=0,
        age=None,
        sex=None,
        location=None,
        metadata_shift=DEFAULT_METADATA_SHIFT,
    ):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 16 * 16 * 32)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        x = F.softmax(x, dim=1)

        if self.lr is not None and _has_value(age) and _has_value(sex) and _has_value(location):
            lr_probs = self._predict_metadata_proba(age, sex, location)
            if genetics == 1:
                lr_probs[0][0] -= DEFAULT_GENETICS_LR_SHIFT
                lr_probs[0][1] += DEFAULT_GENETICS_LR_SHIFT
            if lr_probs[0][1] > lr_probs[0][0]:
                x = _apply_risk_shift(x, metadata_shift)
        elif genetics == 1:
            x = _apply_risk_shift(x, metadata_shift)

        return x


def train(data_dir, output_path='skin_cancer_model.pth', epochs=10, batch_size=64, lr=0.001):
    """Train SkinCancerCNN on an ImageFolder dataset and save the state dict."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_dataset = torchvision.datasets.ImageFolder(root=str(data_dir), transform=build_transform())
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)

    model = SkinCancerCNN(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        total_correct = 0
        total_samples = 0
        last_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            last_loss = loss.item()
            _, predicted = torch.max(outputs, 1)
            total_samples += labels.size(0)
            total_correct += (predicted == labels).sum().item()

        accuracy = 100.0 * total_correct / max(total_samples, 1)
        print(f'Epoch [{epoch + 1}/{epochs}], Loss: {last_loss:.4f}, Accuracy: {accuracy:.2f}%')

    output_path = Path(output_path)
    torch.save(model.state_dict(), str(output_path))
    print(f'Training finished. Saved weights to {output_path}.')
    return model


def main():
    parser = argparse.ArgumentParser(description='Train the DermaPredict CNN model.')
    parser.add_argument(
        '--data-dir',
        required=True,
        help='Path to the training ImageFolder directory (containing benign/ and malignant/ folders).',
    )
    parser.add_argument('--output', default='skin_cancer_model.pth', help='Output path for model weights.')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs.')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size.')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate.')
    args = parser.parse_args()
    train(args.data_dir, output_path=args.output, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)


if __name__ == '__main__':
    main()
