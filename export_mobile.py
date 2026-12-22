"""Export DermaPredict PyTorch CNN and logistic metadata model for the offline iPhone PWA."""

import json
from pathlib import Path

import joblib
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'skin_cancer_model.pth'
LOGISTIC_PATH = BASE_DIR / 'logistic.pkl'
SEX_MAP_PATH = BASE_DIR / 'sex.json'
LOC_MAP_PATH = BASE_DIR / 'loc.json'
RESULT_MAP_PATH = BASE_DIR / 'result.json'
OUTPUT_DIR = BASE_DIR / 'mobile' / 'model'


class SkinCancerCNNExport(nn.Module):
    """Pure image CNN architecture matching skin_cancer_model.pth for ONNX export."""

    def __init__(self, num_classes=2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(in_features=16 * 16 * 32, out_features=128)
        self.fc2 = nn.Linear(in_features=128, out_features=num_classes)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.reshape(-1, 16 * 16 * 32)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return F.softmax(x, dim=1)


def export_onnx(output_path: Path):
    model = SkinCancerCNNExport(num_classes=2)
    try:
        state_dict = torch.load(str(MODEL_PATH), map_location='cpu', weights_only=True)
    except TypeError:
        state_dict = torch.load(str(MODEL_PATH), map_location='cpu')
    model.load_state_dict(state_dict)
    model.eval()

    dummy_input = torch.zeros(1, 3, 64, 64, dtype=torch.float32)
    export_kwargs = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['image'],
        output_names=['probabilities'],
        dynamic_axes={'image': {0: 'batch_size'}, 'probabilities': {0: 'batch_size'}},
    )
    try:
        torch.onnx.export(model, dummy_input, str(output_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy_input, str(output_path), **export_kwargs)

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        sample = torch.linspace(0, 1, 1 * 3 * 64 * 64, dtype=torch.float32).reshape(1, 3, 64, 64)
        sample_out = model(sample)[0].tolist()
    print(f'Exported & validated ONNX model: {output_path} ({output_path.stat().st_size / 1e6:.2f} MB)')
    return sample_out


def export_metadata(output_path: Path, parity_probs):
    with open(SEX_MAP_PATH, 'r', encoding='utf-8') as f:
        sex_map = json.load(f)
    with open(LOC_MAP_PATH, 'r', encoding='utf-8') as f:
        loc_map = json.load(f)
    with open(RESULT_MAP_PATH, 'r', encoding='utf-8') as f:
        result_map = json.load(f)

    lr_model = joblib.load(str(LOGISTIC_PATH))
    metadata = {
        'imageSize': [64, 64],
        'metadataShift': 0.05,
        'geneticsLrShift': 0.10,
        'logisticRegression': {
            'features': ['age', 'sex', 'localization'],
            'classes': [int(c) for c in lr_model.classes_.tolist()],
            'coef': [float(v) for v in lr_model.coef_[0].tolist()],
            'intercept': float(lr_model.intercept_[0]),
        },
        'sexMap': sex_map,
        'locMap': loc_map,
        'resultMap': result_map,
        'messages': {
            '0': (
                'Predicted to be a benign growth. '
                'Please bear in mind that this is not a formal medical diagnosis.'
            ),
            '1': (
                'Predicted to be a potentially malignant (cancerous) growth. '
                'Please consult a dermatologist promptly and bear in mind that this is not a formal medical diagnosis.'
            ),
        },
        'parityReference': {
            'description': 'PyTorch output for linspace(0, 1, 3*64*64) reshaped (1, 3, 64, 64)',
            'probabilities': [round(float(p), 7) for p in parity_probs],
        },
    }
    output_path.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(f'Exported metadata JSON: {output_path}')


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    parity_probs = export_onnx(OUTPUT_DIR / 'skin_cancer_model.onnx')
    export_metadata(OUTPUT_DIR / 'metadata.json', parity_probs)


if __name__ == '__main__':
    main()
