import json
import os
from pathlib import Path

import joblib
import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from model import SkinCancerCNN, build_transform

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'skin_cancer_model.pth'
LOGISTIC_PATH = BASE_DIR / 'logistic.pkl'
SEX_MAP_PATH = BASE_DIR / 'sex.json'
LOC_MAP_PATH = BASE_DIR / 'loc.json'
RESULT_MAP_PATH = BASE_DIR / 'result.json'

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}
MAX_UPLOAD_MB = int(os.environ.get('MAX_UPLOAD_MB', '10'))
MIN_AGE = 0
MAX_AGE = 120

CLASSIFY_MESSAGES = {
    0: (
        'Predicted to be a benign growth. '
        'Please bear in mind that this is not a formal medical diagnosis.'
    ),
    1: (
        'Predicted to be a potentially malignant (cancerous) growth. '
        'Please consult a dermatologist promptly and bear in mind that this is not a formal medical diagnosis.'
    ),
}

app = Flask(__name__, static_url_path='/static')
app.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_MB * 1024 * 1024


def _load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


SEX_MAP = _load_json(SEX_MAP_PATH)
LOC_MAP = _load_json(LOC_MAP_PATH)
RESULT_MAP = _load_json(RESULT_MAP_PATH)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PREPROCESS = build_transform()


def _load_state_dict(path, device):
    try:
        return torch.load(str(path), map_location=device, weights_only=True)
    except TypeError:
        return torch.load(str(path), map_location=device)


def _load_models():
    lr_model = None
    if LOGISTIC_PATH.exists():
        try:
            lr_model = joblib.load(str(LOGISTIC_PATH))
        except Exception as exc:
            app.logger.warning('Could not load logistic metadata model (%s); continuing with CNN only.', exc)

    cnn_model = SkinCancerCNN(num_classes=2, lr_model=lr_model).to(DEVICE)
    state_dict = _load_state_dict(MODEL_PATH, DEVICE)
    cnn_model.load_state_dict(state_dict)
    cnn_model.eval()
    return cnn_model, lr_model is not None


model, METADATA_MODEL_LOADED = _load_models()


def _allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def _get_param(name, form_data, query_args, default=None):
    """Read a field from POST form data first, falling back to query parameters."""
    if name in form_data and form_data.get(name) != '':
        return form_data.get(name)
    if name in query_args and query_args.get(name) != '':
        return query_args.get(name)
    return default


def _parse_metadata(form_data, query_args):
    """Parse and validate optional patient metadata from form data or query args."""
    raw_genetics = _get_param('history', form_data, query_args)
    if raw_genetics is None:
        raw_genetics = _get_param('genetics', form_data, query_args, default='0')

    normalized_genetics = str(raw_genetics).strip().lower()
    if normalized_genetics in {'1', 'yes', 'true', 'y'}:
        genetics = 1
    elif normalized_genetics in {'0', 'no', 'false', 'n', '', 'empty'}:
        genetics = 0
    else:
        raise ValueError('Invalid value for family history. Please select Yes or No.')

    raw_age = _get_param('age', form_data, query_args)
    age = None
    if raw_age is not None and str(raw_age).strip().lower() not in {'', 'empty'}:
        try:
            age = float(raw_age)
        except ValueError as exc:
            raise ValueError('Age must be a valid number.') from exc
        if age < MIN_AGE or age > MAX_AGE:
            raise ValueError(f'Age must be between {MIN_AGE} and {MAX_AGE}.')

    raw_sex = _get_param('sex', form_data, query_args)
    sex_label = None
    sex_encoded = None
    if raw_sex is not None and str(raw_sex).strip().lower() not in {'', 'empty'}:
        sex_label = str(raw_sex).strip().lower()
        if sex_label not in SEX_MAP:
            raise ValueError(f'Unsupported sex value: "{sex_label}".')
        sex_encoded = SEX_MAP[sex_label]

    raw_location = _get_param('location', form_data, query_args)
    location_label = None
    location_encoded = None
    if raw_location is not None and str(raw_location).strip().lower() not in {'', 'empty'}:
        location_label = str(raw_location).strip().lower()
        if location_label not in LOC_MAP:
            raise ValueError(f'Unsupported lesion location: "{location_label}".')
        location_encoded = LOC_MAP[location_label]

    metadata_model_applied = (
        METADATA_MODEL_LOADED
        and age is not None
        and sex_encoded is not None
        and location_encoded is not None
    )

    return {
        'genetics': genetics,
        'age': age,
        'sex': sex_encoded,
        'sex_label': sex_label,
        'location': location_encoded,
        'location_label': location_label,
        'metadata_model_applied': metadata_model_applied,
        'genetics_applied': genetics == 1,
    }


def _load_image(file_storage):
    """Validate, EXIF-orient, and convert an uploaded image file to RGB."""
    if not file_storage or not file_storage.filename:
        raise ValueError('No image file was selected. Please upload a PNG or JPEG image.')
    if not _allowed_file(file_storage.filename):
        allowed = ', '.join(sorted(ext.upper() for ext in ALLOWED_EXTENSIONS))
        raise ValueError(f'Unsupported file type. Please upload one of: {allowed}.')

    try:
        image = Image.open(file_storage.stream)
        image = ImageOps.exif_transpose(image)
        image = image.convert('RGB')
        image.load()
        return image
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError('The uploaded file could not be read as a valid image.') from exc


def preprocess_image(image):
    """Convert a PIL image into a batched tensor ready for SkinCancerCNN."""
    rgb_image = image.convert('RGB') if image.mode != 'RGB' else image
    return PREPROCESS(rgb_image).unsqueeze(0).to(DEVICE)


def run_prediction(file_storage, form_data, query_args):
    """Execute end-to-end validation, preprocessing, and model inference."""
    image = _load_image(file_storage)
    metadata = _parse_metadata(form_data, query_args)
    image_tensor = preprocess_image(image)

    with torch.no_grad():
        output = model(
            image_tensor,
            genetics=metadata['genetics'],
            age=metadata['age'],
            sex=metadata['sex'],
            location=metadata['location'],
        )
        probabilities = output[0].detach().cpu()
        predicted_class = int(torch.argmax(probabilities).item())
        benign_prob = float(probabilities[0].item())
        malignant_prob = float(probabilities[1].item())

    raw_label = RESULT_MAP.get(str(predicted_class), 'unknown')
    display_label = 'Potentially Malignant' if predicted_class == 1 else 'Benign'

    return {
        'predicted_class': predicted_class,
        'label': raw_label,
        'display_label': display_label,
        'result': CLASSIFY_MESSAGES.get(predicted_class, 'Unknown prediction result.'),
        'confidence': round((malignant_prob if predicted_class == 1 else benign_prob) * 100, 1),
        'probabilities': {
            'benign': round(benign_prob * 100, 1),
            'malignant': round(malignant_prob * 100, 1),
        },
        'metadata': {
            'family_history': 'Yes' if metadata['genetics'] == 1 else 'No',
            'age': int(metadata['age']) if metadata['age'] is not None and metadata['age'].is_integer() else metadata['age'],
            'sex': metadata['sex_label'],
            'location': metadata['location_label'],
            'metadata_model_applied': metadata['metadata_model_applied'],
        },
    }


def _wants_json_error():
    return request.path.startswith('/api/')


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_error):
    message = f'The uploaded file is too large. Maximum allowed size is {MAX_UPLOAD_MB} MB.'
    if _wants_json_error():
        return jsonify({'error': message}), 413
    return render_template('error.html', error_message=message), 413


@app.route('/')
def homepage():
    return render_template('index.html')


@app.route('/instruction')
def instruction_page():
    return render_template('instruction.html', max_upload_mb=MAX_UPLOAD_MB)


@app.route('/image-upload')
def image_upload():
    locations = sorted(LOC_MAP.keys())
    sexes = sorted(SEX_MAP.keys())
    return render_template(
        'image-upload.html',
        locations=locations,
        sexes=sexes,
        max_upload_mb=MAX_UPLOAD_MB,
    )


@app.route('/health')
def health_check():
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'metadata_model_loaded': METADATA_MODEL_LOADED,
        'device': str(DEVICE),
    })


@app.route('/predict', methods=['POST'])
def predict():
    try:
        file_storage = request.files.get('file')
        prediction = run_prediction(file_storage, request.form, request.args)
        return render_template('result.html', **prediction)
    except ValueError as exc:
        return render_template('error.html', error_message=str(exc)), 400
    except Exception:
        app.logger.exception('Unexpected error while running prediction')
        return (
            render_template(
                'error.html',
                error_message='An unexpected error occurred while analyzing the image. Please try again.',
            ),
            500,
        )


@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        file_storage = request.files.get('file')
        prediction = run_prediction(file_storage, request.form, request.args)
        return jsonify(prediction), 200
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    except Exception:
        app.logger.exception('Unexpected error while running API prediction')
        return jsonify({'error': 'An unexpected error occurred while analyzing the image.'}), 500


if __name__ == '__main__':
    host = os.environ.get('HOST', '0.0.0.0')
    port = int(os.environ.get('PORT', '5000'))
    debug = os.environ.get('FLASK_DEBUG', '').lower() in {'1', 'true', 'yes'}
    app.run(host=host, port=port, debug=debug)
