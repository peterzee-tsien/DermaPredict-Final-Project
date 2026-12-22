import io
import math
import pytest
import torch
from PIL import Image

import app as dermapredict_app
from model import SkinCancerCNN


def _make_image_bytes(mode='RGB', fmt='PNG', size=(80, 80), color=(180, 120, 100)):
    buf = io.BytesIO()
    if mode == 'RGBA':
        img = Image.new(mode, size, color + (255,))
    elif mode == 'L':
        img = Image.new(mode, size, 128)
    else:
        img = Image.new(mode, size, color)
    img.save(buf, format=fmt)
    buf.seek(0)
    return buf


@pytest.fixture
def client():
    dermapredict_app.app.config['TESTING'] = True
    with dermapredict_app.app.test_client() as test_client:
        yield test_client


def test_pages_render(client):
    for path in ['/', '/instruction', '/image-upload']:
        resp = client.get(path)
        assert resp.status_code == 200
        assert b'DermaPredict' in resp.data
        assert b'DERMATOLOGIST' in resp.data


def test_upload_page_includes_sex_and_all_locations(client):
    resp = client.get('/image-upload')
    html = resp.data.decode('utf-8')
    assert 'name="sex"' in html
    for loc in dermapredict_app.LOC_MAP:
        assert f'value="{loc}"' in html
    for sex in dermapredict_app.SEX_MAP:
        assert f'value="{sex}"' in html


def test_health_endpoint(client):
    resp = client.get('/health')
    assert resp.status_code == 200
    data = resp.get_json()
    assert data['status'] == 'ok'
    assert data['model_loaded'] is True
    assert 'metadata_model_loaded' in data
    assert 'device' in data


def test_predict_rgb_png_and_jpeg(client):
    for fmt, ext in [('PNG', 'png'), ('JPEG', 'jpg')]:
        resp = client.post(
            '/predict',
            data={'file': (_make_image_bytes('RGB', fmt), f'lesion.{ext}')},
            content_type='multipart/form-data',
        )
        assert resp.status_code == 200
        html = resp.data.decode('utf-8')
        assert 'Classification Result' in html
        assert 'progressbar' in html


def test_api_predict_handles_rgba_and_grayscale(client):
    for mode in ['RGB', 'RGBA', 'L']:
        resp = client.post(
            '/api/predict',
            data={'file': (_make_image_bytes(mode, 'PNG'), f'lesion_{mode}.png')},
            content_type='multipart/form-data',
        )
        assert resp.status_code == 200, resp.get_data(as_text=True)
        payload = resp.get_json()
        assert payload['predicted_class'] in (0, 1)
        benign = payload['probabilities']['benign']
        malignant = payload['probabilities']['malignant']
        assert 0.0 <= benign <= 100.0
        assert 0.0 <= malignant <= 100.0
        assert math.isclose(benign + malignant, 100.0, abs_tol=0.2)


def test_api_predict_uses_post_form_metadata(client):
    resp = client.post(
        '/api/predict',
        data={
            'file': (_make_image_bytes('RGB', 'PNG'), 'lesion.png'),
            'history': 'Yes',
            'age': '75',
            'sex': 'male',
            'location': 'scalp',
        },
        content_type='multipart/form-data',
    )
    assert resp.status_code == 200
    meta = resp.get_json()['metadata']
    assert meta['family_history'] == 'Yes'
    assert meta['age'] == 75
    assert meta['sex'] == 'male'
    assert meta['location'] == 'scalp'
    assert meta['metadata_model_applied'] is dermapredict_app.METADATA_MODEL_LOADED


def test_api_predict_query_param_fallback(client):
    resp = client.post(
        '/api/predict?genetics=1&age=60&sex=female&location=hand',
        data={'file': (_make_image_bytes('RGB', 'PNG'), 'lesion.png')},
        content_type='multipart/form-data',
    )
    assert resp.status_code == 200
    meta = resp.get_json()['metadata']
    assert meta['family_history'] == 'Yes'
    assert meta['age'] == 60
    assert meta['sex'] == 'female'
    assert meta['location'] == 'hand'


@pytest.mark.parametrize(
    'payload,expected_substring',
    [
        ({}, 'No image file'),
        ({'file': (io.BytesIO(b'not an image'), 'test.txt')}, 'Unsupported file type'),
        ({'file': (io.BytesIO(b'corrupted bytes'), 'bad.png')}, 'could not be read'),
        (
            {'file': (_make_image_bytes, 'ok.png'), 'age': '200'},
            'Age must be between',
        ),
        (
            {'file': (_make_image_bytes, 'ok.png'), 'sex': 'invalid'},
            'Unsupported sex value',
        ),
        (
            {'file': (_make_image_bytes, 'ok.png'), 'location': 'mars'},
            'Unsupported lesion location',
        ),
    ],
)
def test_api_predict_validation_errors(client, payload, expected_substring):
    data = dict(payload)
    if 'file' in data and callable(data['file'][0]):
        data['file'] = (data['file'][0](), data['file'][1])
    resp = client.post('/api/predict', data=data, content_type='multipart/form-data')
    assert resp.status_code == 400
    assert expected_substring in resp.get_json()['error']


def test_html_predict_error_returns_400(client):
    resp = client.post('/predict', data={}, content_type='multipart/form-data')
    assert resp.status_code == 400
    assert b'No image file' in resp.data


def test_model_risk_shift_keeps_valid_probabilities():
    class AlwaysHighRiskLR:
        def predict_proba(self, _features):
            return [[0.1, 0.9]]

    cnn = SkinCancerCNN(num_classes=2, lr_model=AlwaysHighRiskLR())
    cnn.eval()
    sample = torch.zeros(1, 3, 64, 64)
    with torch.no_grad():
        base_out = cnn(sample)
        shifted_out = cnn(sample, genetics=1, age=80, sex=1, location=2, metadata_shift=0.95)
    assert torch.all(base_out >= 0.0) and torch.all(base_out <= 1.0)
    assert torch.all(shifted_out >= 0.0) and torch.all(shifted_out <= 1.0)
    assert math.isclose(float(shifted_out.sum().item()), 1.0, abs_tol=1e-5)
    assert float(shifted_out[0, 1]) >= float(base_out[0, 1])


def test_metadata_model_loads_without_double_softmax_distortion():
    resp_sample = _make_image_bytes('RGB', 'PNG', size=(64, 64))
    image = Image.open(resp_sample)
    tensor = dermapredict_app.preprocess_image(image)
    with torch.no_grad():
        direct = dermapredict_app.model(tensor)[0]
    assert math.isclose(float(direct.sum().item()), 1.0, abs_tol=1e-5)
    assert torch.all(direct >= 0.0) and torch.all(direct <= 1.0)
