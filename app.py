from flask import Flask, render_template, request, jsonify
from feature_extractor import extract_features, FEATURE_NAMES
import pickle
import os
import re

app = Flask(__name__)

# ── Load model ────────────────────────────────────────────────────────────────
model = None

def load_model():
    global model
    if os.path.exists("model.pkl"):
        with open("model.pkl", "rb") as f:
            model = pickle.load(f)
        print("Model loaded successfully!")
    else:
        print("No model found. Run train_model.py first!")

# ── Validate URL format ───────────────────────────────────────────────────────
def is_valid_url(url):
    pattern = re.compile(
        r'^(https?://)'
        r'(\S+)'
        r'(\.[a-zA-Z]{2,})'
    )
    return bool(pattern.match(url))

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({
            'error': 'Model not loaded. Run train_model.py first!'
        }), 500

    data = request.get_json()
    url  = data.get('url', '').strip()

    if not url:
        return jsonify({'error': 'Please enter a URL'}), 400

    # Add http if missing
    if not url.startswith('http'):
        url = 'http://' + url

    if not is_valid_url(url):
        return jsonify({'error': 'Invalid URL format'}), 400
    from feature_extractor import domain_exists
    if not domain_exists(url):
        return jsonify({
            'url':             url,
            'prediction':      1,
            'label':           'PHISHING',
            'phishing_prob':   99.0,
            'legitimate_prob': 1.0,
            'risk_factors':    ['Domain does not exist — cannot be a legitimate website'],
            'features': {}
        })
    # Extract features
    features = extract_features(url)

    # Predict
    prediction    = model.predict([features])[0]
    probabilities = model.predict_proba([features])[0]

    phishing_prob   = round(probabilities[1] * 100, 2)
    legitimate_prob = round(probabilities[0] * 100, 2)

    # Feature breakdown for explanation
    feature_dict = dict(zip(FEATURE_NAMES, features))

    # Risk factors
    risk_factors = []
    if feature_dict['has_ip']:
        risk_factors.append("Uses IP address instead of domain name")
    if feature_dict['num_at'] > 0:
        risk_factors.append("Contains @ symbol — can redirect to different domain")
    if feature_dict['suspicious_keywords'] > 0:
        risk_factors.append(f"Contains {feature_dict['suspicious_keywords']} suspicious keyword(s)")
    if feature_dict['num_hyphens'] > 2:
        risk_factors.append(f"Excessive hyphens ({feature_dict['num_hyphens']}) — common in phishing domains")
    if feature_dict['url_length'] > 75:
        risk_factors.append(f"Very long URL ({feature_dict['url_length']} chars) — used to hide real domain")
    if feature_dict['subdomain_count'] > 2:
        risk_factors.append(f"Too many subdomains ({feature_dict['subdomain_count']}) — mimicking legitimate sites")
    if not feature_dict['has_https']:
        risk_factors.append("No HTTPS — connection is not encrypted")
    if feature_dict['has_double_slash']:
        risk_factors.append("Double slash in URL path — suspicious redirect")
    if feature_dict['tld_length'] <= 2 and feature_dict['tld_length'] > 0:
        risk_factors.append("Short TLD — free domains (.tk, .ml, .ga) commonly used by phishers")

    return jsonify({
        'url':             url,
        'prediction':      int(prediction),
        'label':           'PHISHING' if prediction == 1 else 'LEGITIMATE',
        'phishing_prob':   phishing_prob,
        'legitimate_prob': legitimate_prob,
        'risk_factors':    risk_factors,
        'features': {
            'URL Length':         feature_dict['url_length'],
            'Suspicious Keywords': feature_dict['suspicious_keywords'],
            'Has IP Address':     'Yes' if feature_dict['has_ip'] else 'No',
            'Has HTTPS':          'Yes' if feature_dict['has_https'] else 'No',
            'Subdomain Count':    feature_dict['subdomain_count'],
            'Num Hyphens':        feature_dict['num_hyphens'],
            'Entropy':            feature_dict['entropy'],
        }
    })

if __name__ == '__main__':
    load_model()
    print("\n  Phishing Detector running at http://127.0.0.1:5000\n")
    app.run(debug=True)
