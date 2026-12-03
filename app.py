import os
import pickle
import numpy as np
from flask import Flask, render_template_string, request
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CANDIDATE_PATHS = [
    os.path.join(BASE_DIR, "naive.pkl"),
    os.path.join(BASE_DIR, "models", "naive.pkl"),
    os.path.join(BASE_DIR, "model", "naive.pkl"),
    os.path.join(BASE_DIR, "artifacts", "naive.pkl"),
]


def load_or_fallback_model():
    for path in CANDIDATE_PATHS:
        if os.path.isfile(path):
            with open(path, "rb") as f:
                loaded = pickle.load(f)
            return loaded, f"Loaded model from {os.path.relpath(path, BASE_DIR)}", None

    # Fallback model so Render starts cleanly even if naive.pkl wasn't pushed yet
    fallback = MultinomialNB()
    X_demo = np.array([
        [1, 0, 1, 0, 0],
        [2, 0, 1, 0, 1],
        [0, 1, 0, 1, 0],
        [0, 2, 0, 1, 1],
    ])
    y_demo = np.array(["positive", "positive", "negative", "negative"])
    fallback.fit(X_demo, y_demo)

    warning = (
        "naive.pkl was not found in the deployed repository. "
        "Running a temporary fallback MultinomialNB model (5 features). "
        "Make sure naive.pkl is committed to GitHub and not listed in .gitignore."
    )
    return fallback, "Fallback MultinomialNB (demo)", warning


model, model_source, startup_warning = load_or_fallback_model()
n_features = int(getattr(model, "n_features_in_", 5))
classes = [str(c) for c in getattr(model, "classes_", ["negative", "positive"])]

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Multinomial Naive Bayes Predictor</title>
  <style>
    :root {
      --bg: #0b1020;
      --card: #121a31;
      --card-border: rgba(255, 255, 255, 0.08);
      --text: #eef2ff;
      --muted: #9aa7cc;
      --accent: #6366f1;
      --accent-hover: #4f46e5;
      --positive: #10b981;
      --negative: #f43f5e;
      --warn-bg: rgba(245, 158, 11, 0.14);
      --warn-border: rgba(245, 158, 11, 0.4);
      --warn-text: #fcd34d;
      --input-bg: #0a0f1d;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: radial-gradient(circle at top, #182244 0%, var(--bg) 60%);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
    }

    .container {
      width: 100%;
      max-width: 720px;
      background: var(--card);
      border: 1px solid var(--card-border);
      border-radius: 18px;
      padding: 32px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
    }

    .badge {
      display: inline-block;
      font-size: 12px;
      font-weight: 600;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: #a5b4fc;
      background: rgba(99, 102, 241, 0.15);
      border: 1px solid rgba(99, 102, 241, 0.35);
      padding: 5px 10px;
      border-radius: 999px;
      margin-bottom: 14px;
    }

    h1 {
      font-size: 26px;
      font-weight: 700;
      margin-bottom: 8px;
    }

    .subtitle {
      color: var(--muted);
      font-size: 14px;
      line-height: 1.5;
      margin-bottom: 18px;
    }

    .warn-box {
      margin-bottom: 20px;
      padding: 13px 15px;
      border-radius: 12px;
      background: var(--warn-bg);
      border: 1px solid var(--warn-border);
      color: var(--warn-text);
      font-size: 13px;
      line-height: 1.45;
    }

    .meta-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
      margin-bottom: 24px;
    }

    .meta-box {
      background: var(--input-bg);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      padding: 12px 14px;
    }

    .meta-label {
      font-size: 11px;
      text-transform: uppercase;
      color: var(--muted);
      letter-spacing: 0.05em;
      margin-bottom: 4px;
    }

    .meta-value {
      font-size: 14px;
      font-weight: 600;
      color: var(--text);
      word-break: break-word;
    }

    label {
      display: block;
      font-size: 14px;
      font-weight: 600;
      margin-bottom: 8px;
    }

    textarea {
      width: 100%;
      min-height: 110px;
      background: var(--input-bg);
      color: var(--text);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      padding: 14px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 13px;
      line-height: 1.5;
      resize: vertical;
      transition: border-color 0.2s, box-shadow 0.2s;
    }

    textarea:focus {
      outline: none;
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.25);
    }

    .actions {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      margin-top: 16px;
    }

    button {
      border: none;
      border-radius: 10px;
      padding: 11px 18px;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
      transition: transform 0.12s ease, background-color 0.2s ease;
    }

    button:active {
      transform: scale(0.98);
    }

    .btn-primary {
      background: var(--accent);
      color: #fff;
    }

    .btn-primary:hover {
      background: var(--accent-hover);
    }

    .btn-secondary {
      background: rgba(255, 255, 255, 0.07);
      color: var(--text);
      border: 1px solid var(--card-border);
    }

    .btn-secondary:hover {
      background: rgba(255, 255, 255, 0.12);
    }

    .result-card {
      margin-top: 24px;
      padding: 20px;
      border-radius: 14px;
      background: var(--input-bg);
      border: 1px solid var(--card-border);
    }

    .prediction-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 14px;
    }

    .prediction-pill {
      padding: 6px 14px;
      border-radius: 999px;
      font-weight: 700;
      font-size: 14px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }

    .pill-positive {
      background: rgba(16, 185, 129, 0.16);
      color: #34d399;
      border: 1px solid rgba(16, 185, 129, 0.35);
    }

    .pill-negative {
      background: rgba(244, 63, 94, 0.16);
      color: #fb7185;
      border: 1px solid rgba(244, 63, 94, 0.35);
    }

    .pill-default {
      background: rgba(99, 102, 241, 0.16);
      color: #a5b4fc;
      border: 1px solid rgba(99, 102, 241, 0.35);
    }

    .prob-item {
      margin-top: 10px;
    }

    .prob-header {
      display: flex;
      justify-content: space-between;
      font-size: 13px;
      color: var(--muted);
      margin-bottom: 5px;
    }

    .bar-track {
      height: 8px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.08);
      overflow: hidden;
    }

    .bar-fill {
      height: 100%;
      background: linear-gradient(90deg, #6366f1, #22d3ee);
      border-radius: 999px;
    }

    .error-box {
      margin-top: 20px;
      padding: 14px 16px;
      border-radius: 12px;
      background: rgba(244, 63, 94, 0.14);
      border: 1px solid rgba(244, 63, 94, 0.4);
      color: #fda4af;
      font-size: 13px;
    }
  </style>
</head>
<body>
  <div class="container">
    <span class="badge">MultinomialNB • Render Ready</span>
    <h1>Naive Bayes Prediction Studio</h1>
    <p class="subtitle">
      Enter {{ n_features }} comma-separated numeric feature values to classify into
      <strong>{{ classes | join(" / ") }}</strong>.
    </p>

    {% if startup_warning %}
      <div class="warn-box">{{ startup_warning }}</div>
    {% endif %}

    <div class="meta-grid">
      <div class="meta-box">
        <div class="meta-label">Expected Features</div>
        <div class="meta-value">{{ n_features }}</div>
      </div>
      <div class="meta-box">
        <div class="meta-label">Target Classes</div>
        <div class="meta-value">{{ classes | join(", ") }}</div>
      </div>
      <div class="meta-box">
        <div class="meta-label">Model Source</div>
        <div class="meta-value">{{ model_source }}</div>
      </div>
    </div>

    <form method="POST">
      <label for="features">Feature Vector (comma-separated numbers)</label>
      <textarea id="features" name="features" placeholder="e.g. 0, 1, 0, 2, ...">{{ raw_input }}</textarea>

      <div class="actions">
        <button type="submit" class="btn-primary">Predict Class</button>
        <button type="button" class="btn-secondary" onclick="fillSample()">Fill {{ n_features }} Sample Values</button>
        <button type="button" class="btn-secondary" onclick="clearForm()">Clear</button>
      </div>
    </form>

    {% if error %}
      <div class="error-box">{{ error }}</div>
    {% endif %}

    {% if prediction is not none %}
      <div class="result-card">
        <div class="prediction-row">
          <span style="font-weight: 600; color: var(--muted);">Predicted Output</span>
          <span class="prediction-pill {{ 'pill-positive' if prediction == 'positive' else ('pill-negative' if prediction == 'negative' else 'pill-default') }}">
            {{ prediction }}
          </span>
        </div>

        {% if probabilities %}
          {% for label, prob in probabilities %}
            <div class="prob-item">
              <div class="prob-header">
                <span>{{ label }}</span>
                <span>{{ "%.2f"|format(prob * 100) }}%</span>
              </div>
              <div class="bar-track">
                <div class="bar-fill" style="width: {{ (prob * 100)|round(2) }}%;"></div>
              </div>
            </div>
          {% endfor %}
        {% endif %}
      </div>
    {% endif %}
  </div>

  <script>
    function fillSample() {
      const count = {{ n_features if n_features > 0 else 5 }};
      const sample = Array.from({ length: count }, (_, i) => (i % 3 === 0 ? "1" : "0"));
      document.getElementById("features").value = sample.join(", ");
    }

    function clearForm() {
      document.getElementById("features").value = "";
    }
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probabilities = []
    error = None
    raw_input = ""

    if request.method == "POST":
        raw_input = request.form.get("features", "").strip()
        try:
            parts = [p.strip() for p in raw_input.split(",") if p.strip() != ""]
            if not parts:
                raise ValueError("Please enter numeric feature values separated by commas.")

            values = np.array([[float(x) for x in parts]], dtype=float)

            if n_features > 0 and values.shape[1] != n_features:
                raise ValueError(
                    f"Expected {n_features} features, but received {values.shape[1]}."
                )

            pred_val = model.predict(values)[0]
            prediction = str(pred_val)

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(values)[0]
                probabilities = list(zip(classes, probs))
        except Exception as exc:
            error = str(exc)

    return render_template_string(
        HTML_TEMPLATE,
        n_features=n_features,
        classes=classes,
        model_source=model_source,
        startup_warning=startup_warning,
        prediction=prediction,
        probabilities=probabilities,
        error=error,
        raw_input=raw_input,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
