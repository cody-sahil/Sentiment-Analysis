import os
import pickle

from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "sentiment.pkl"), "rb") as f:
    model = pickle.load(f)
with open(os.path.join(BASE_DIR, "vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)

CLASSES = [str(c) for c in model.classes_]  # ['negative', 'positive']


def analyze(text: str) -> dict:
    features = vectorizer.transform([text])
    probs = model.predict_proba(features)[0]
    scores = {c: float(p) for c, p in zip(CLASSES, probs)}
    label = max(scores, key=scores.get)
    return {
        "label": label,
        "confidence": round(scores[label] * 100, 1),
        "scores": {c: round(p * 100, 1) for c, p in scores.items()},
    }


PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Sentiment Analyzer</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg1: #0f172a;
      --bg2: #1e1b4b;
      --card: rgba(255, 255, 255, 0.07);
      --border: rgba(255, 255, 255, 0.14);
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #818cf8;
      --accent2: #c084fc;
      --pos: #34d399;
      --neg: #f87171;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      min-height: 100vh;
      font-family: 'Inter', system-ui, -apple-system, sans-serif;
      color: var(--text);
      background:
        radial-gradient(circle at 15% 20%, rgba(129,140,248,.25), transparent 40%),
        radial-gradient(circle at 85% 80%, rgba(192,132,252,.22), transparent 40%),
        linear-gradient(135deg, var(--bg1), var(--bg2));
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px 16px;
    }
    .card {
      width: 100%;
      max-width: 640px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 24px;
      padding: 40px 36px;
      backdrop-filter: blur(18px);
      -webkit-backdrop-filter: blur(18px);
      box-shadow: 0 25px 60px rgba(0,0,0,.45);
    }
    .badge {
      display: inline-block;
      font-size: 12px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase;
      color: var(--accent);
      background: rgba(129,140,248,.12);
      border: 1px solid rgba(129,140,248,.3);
      padding: 6px 12px; border-radius: 999px; margin-bottom: 16px;
    }
    h1 {
      font-size: clamp(28px, 6vw, 38px);
      font-weight: 800; line-height: 1.15; margin-bottom: 10px;
      background: linear-gradient(90deg, #fff, var(--accent2));
      -webkit-background-clip: text; background-clip: text; color: transparent;
    }
    .sub { color: var(--muted); font-size: 15px; line-height: 1.6; margin-bottom: 28px; }
    textarea {
      width: 100%; min-height: 140px; resize: vertical;
      background: rgba(15,23,42,.6);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px; font: inherit; font-size: 15px; line-height: 1.6;
      transition: border-color .2s, box-shadow .2s;
    }
    textarea::placeholder { color: #64748b; }
    textarea:focus {
      outline: none; border-color: var(--accent);
      box-shadow: 0 0 0 4px rgba(129,140,248,.2);
    }
    .row { display: flex; align-items: center; justify-content: space-between; margin-top: 8px; font-size: 12px; color: var(--muted); }
    button {
      width: 100%; margin-top: 18px; padding: 15px;
      font: inherit; font-size: 16px; font-weight: 700; color: #fff;
      background: linear-gradient(90deg, var(--accent), var(--accent2));
      border: 0; border-radius: 14px; cursor: pointer;
      transition: transform .15s, box-shadow .2s, opacity .2s;
      box-shadow: 0 10px 25px rgba(129,140,248,.35);
    }
    button:hover { transform: translateY(-2px); box-shadow: 0 14px 30px rgba(129,140,248,.5); }
    button:active { transform: translateY(0); }
    button:disabled { opacity: .6; cursor: wait; }
    .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
    .chip {
      font-size: 12px; color: var(--muted); cursor: pointer;
      border: 1px dashed var(--border); border-radius: 999px; padding: 6px 12px;
      transition: color .2s, border-color .2s;
    }
    .chip:hover { color: var(--text); border-color: var(--accent); }
    #result { display: none; margin-top: 28px; padding: 24px; border-radius: 18px; border: 1px solid var(--border); background: rgba(15,23,42,.55); animation: pop .35s ease; }
    #result.positive { border-color: rgba(52,211,153,.5); }
    #result.negative { border-color: rgba(248,113,113,.5); }
    @keyframes pop { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
    .verdict { display: flex; align-items: center; gap: 16px; margin-bottom: 20px; }
    .emoji { font-size: 48px; line-height: 1; }
    .verdict-label { font-size: 26px; font-weight: 800; text-transform: capitalize; }
    .positive .verdict-label { color: var(--pos); }
    .negative .verdict-label { color: var(--neg); }
    .verdict-conf { color: var(--muted); font-size: 14px; margin-top: 2px; }
    .bar-row { margin-top: 12px; }
    .bar-head { display: flex; justify-content: space-between; font-size: 13px; color: var(--muted); margin-bottom: 6px; text-transform: capitalize; }
    .bar { height: 10px; background: rgba(255,255,255,.08); border-radius: 999px; overflow: hidden; }
    .fill { height: 100%; width: 0; border-radius: 999px; transition: width .7s cubic-bezier(.2,.8,.2,1); }
    .fill.positive { background: linear-gradient(90deg, #10b981, var(--pos)); }
    .fill.negative { background: linear-gradient(90deg, #ef4444, var(--neg)); }
    .error { color: var(--neg); font-size: 14px; margin-top: 14px; display: none; }
    footer { text-align: center; color: #64748b; font-size: 12px; margin-top: 24px; }
    @media (max-width: 480px) { .card { padding: 28px 20px; border-radius: 20px; } }
  </style>
</head>
<body>
  <main class="card">
    <span class="badge">NLP &middot; Naive Bayes + TF-IDF</span>
    <h1>Sentiment Analyzer</h1>
    <p class="sub">Paste a review, tweet or any sentence and find out instantly whether it sounds positive or negative.</p>

    <form id="form">
      <textarea id="text" maxlength="5000" placeholder="e.g. The product quality is amazing and delivery was super fast!" required></textarea>
      <div class="row"><span>Try an example below</span><span id="count">0 / 5000</span></div>
      <div class="chips">
        <span class="chip" data-t="I absolutely love this, it works perfectly and exceeded my expectations!">&#128525; Positive example</span>
        <span class="chip" data-t="Terrible experience. It broke after one day and support never replied.">&#128545; Negative example</span>
      </div>
      <button type="submit" id="btn">Analyze Sentiment</button>
      <p class="error" id="error"></p>
    </form>

    <section id="result">
      <div class="verdict">
        <div class="emoji" id="emoji"></div>
        <div>
          <div class="verdict-label" id="label"></div>
          <div class="verdict-conf" id="conf"></div>
        </div>
      </div>
      <div id="bars"></div>
    </section>

    <footer>Built with Flask &amp; scikit-learn</footer>
  </main>

  <script>
    const form = document.getElementById('form');
    const text = document.getElementById('text');
    const btn = document.getElementById('btn');
    const result = document.getElementById('result');
    const errorBox = document.getElementById('error');

    text.addEventListener('input', () => {
      document.getElementById('count').textContent = text.value.length + ' / 5000';
    });
    document.querySelectorAll('.chip').forEach(c => c.addEventListener('click', () => {
      text.value = c.dataset.t;
      text.dispatchEvent(new Event('input'));
      text.focus();
    }));

    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      errorBox.style.display = 'none';
      btn.disabled = true; btn.textContent = 'Analyzing...';
      try {
        const res = await fetch('/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: text.value })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Something went wrong');
        show(data);
      } catch (err) {
        errorBox.textContent = err.message;
        errorBox.style.display = 'block';
      } finally {
        btn.disabled = false; btn.textContent = 'Analyze Sentiment';
      }
    });

    function show(d) {
      result.className = d.label;
      result.style.display = 'block';
      document.getElementById('emoji').textContent = d.label === 'positive' ? '\\u{1F60A}' : '\\u{1F61E}';
      document.getElementById('label').textContent = d.label;
      document.getElementById('conf').textContent = d.confidence + '% confidence';
      const bars = document.getElementById('bars');
      bars.innerHTML = '';
      Object.entries(d.scores).forEach(([k, v]) => {
        bars.insertAdjacentHTML('beforeend',
          '<div class="bar-row"><div class="bar-head"><span>' + k + '</span><span>' + v + '%</span></div>' +
          '<div class="bar"><div class="fill ' + k + '" data-w="' + v + '"></div></div></div>');
      });
      requestAnimationFrame(() => requestAnimationFrame(() => {
        bars.querySelectorAll('.fill').forEach(f => f.style.width = f.dataset.w + '%');
      }));
      result.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  </script>
</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(PAGE)


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    if not text:
        return jsonify(error="Please enter some text."), 400
    return jsonify(analyze(text[:5000]))


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
