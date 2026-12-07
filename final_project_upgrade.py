from pathlib import Path
from datetime import datetime
import shutil
import csv
import json

root = Path.cwd()

backup = root / (
    "final_ui_backup_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

for name in [
    "templates/analytics.html",
    "templates/index.html",
    "app_decision.py"
]:
    source = root / name
    if source.exists():
        target = backup / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

# ==========================================
# DASHBOARD STYLING
# ==========================================

css = """
:root{
--navy:#111c36;
--primary:#4f46e5;
--muted:#64748b;
--border:#e2e8f0;
--green:#059669;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{
margin:0;background:#f1f5f9;color:#172554;
font-family:Segoe UI,Arial,sans-serif;
}
a{text-decoration:none}
button,a{ -webkit-tap-highlight-color:transparent }
.sidebar{
position:fixed;left:0;top:0;bottom:0;width:245px;
background:var(--navy);color:white;padding:25px 16px;
overflow-y:auto;display:flex;flex-direction:column;
}
.brand{
display:flex;align-items:center;gap:12px;
font-weight:800;font-size:18px;margin-bottom:40px;
}
.brand img{width:42px;height:42px}
.brand small{
display:block;font-size:10px;
letter-spacing:2px;color:#a5b4fc;
}
.nav-label{
font-size:10px;color:#94a3b8;
letter-spacing:2px;margin:14px 12px;
}
.nav-link{
display:flex;align-items:center;gap:12px;
padding:13px;margin:4px 0;color:#cbd5e1;
border-radius:10px;font-size:14px;
transition:.2s;
}
.nav-link:hover{background:#ffffff12;color:white}
.nav-link.active{
background:linear-gradient(135deg,#4f46e5,#6366f1);
color:white;box-shadow:0 6px 20px #4f46e530;
}
.icon{
width:20px;height:20px;flex-shrink:0;
vertical-align:middle;
}
.online{
margin-top:auto;padding:18px 10px;
font-size:12px;color:#cbd5e1;
}
.dot{
display:inline-block;width:8px;height:8px;
border-radius:50%;background:#34d399;
margin-right:8px;box-shadow:0 0 8px #34d399;
}
.main{
margin-left:245px;padding:28px;
max-width:1900px;
}
.hero{
position:relative;overflow:hidden;color:white;
background:linear-gradient(120deg,#172554,#4338ca,#6366f1);
padding:35px;border-radius:22px;
box-shadow:0 15px 35px #4338ca22;
}
.hero:after{
content:"";position:absolute;right:-70px;top:-100px;
width:320px;height:320px;border:45px solid #ffffff0d;
border-radius:50%;pointer-events:none;
}
.eyebrow{
font-size:11px;letter-spacing:2px;color:#c7d2fe;
font-weight:700;
}
.hero h1{font-size:36px;margin:12px 0}
.hero p{color:#e0e7ff;line-height:1.7;max-width:760px}
.hero a{
display:inline-flex;align-items:center;gap:8px;
background:white;color:#4338ca;padding:12px 18px;
border-radius:10px;font-weight:700;font-size:13px;
}
.stats{
display:grid;
grid-template-columns:repeat(4,minmax(0,1fr));
gap:18px;margin:25px 0;
}
.card,.panel,.figure{
background:white;border:1px solid var(--border);
border-radius:17px;box-shadow:0 6px 22px #17255408;
}
.card{padding:22px}
.card-icon{
display:flex;align-items:center;justify-content:center;
width:43px;height:43px;background:#eef2ff;
color:var(--primary);border-radius:12px;
margin-bottom:18px;
}
.card strong{
font-size:30px;color:#172554;
font-variant-numeric:tabular-nums;
}
.card p{color:var(--muted);font-size:13px;margin:8px 0 0}
.section-title{
display:flex;align-items:center;gap:10px;
font-size:22px;margin:35px 0 16px;
}
.section-title .icon{color:var(--primary)}
.panel{padding:23px;overflow-x:auto}
table{width:100%;border-collapse:collapse;min-width:600px}
th,td{
text-align:left;padding:15px 12px;
border-bottom:1px solid #eef2f7;
font-size:14px;
}
th{
background:#f8fafc;font-size:11px;
text-transform:uppercase;color:var(--muted);
letter-spacing:.8px;
}
tr:last-child td{border-bottom:0}
tr.highlight{background:#eef2ff;font-weight:600}
.pill{
display:inline-block;background:#ecfdf5;
color:#047857;padding:6px 10px;border-radius:8px;
font-size:12px;font-weight:700;
}
.performance-bar{
height:7px;width:100%;border-radius:10px;
background:#e2e8f0;margin-top:7px;min-width:80px;
}
.performance-bar i{
display:block;height:100%;border-radius:10px;
background:linear-gradient(90deg,#6366f1,#8b5cf6);
}
.filters{
display:flex;gap:9px;flex-wrap:wrap;margin:18px 0;
}
.filter{
background:white;border:1px solid var(--border);
padding:10px 17px;border-radius:10px;
color:#475569;cursor:pointer;font-weight:600;
}
.filter.active{background:#4f46e5;color:white}
.figures{
display:grid;
grid-template-columns:repeat(2,minmax(0,1fr));gap:20px;
}
.figure{
padding:20px;transition:transform .2s,box-shadow .2s;
}
.figure:hover{
transform:translateY(-3px);
box-shadow:0 12px 35px #17255412;
}
.figure h3{font-size:15px;margin:0 0 14px}
.figure img{
width:100%;height:290px;object-fit:contain;
background:white;cursor:zoom-in;
}
.figure-actions{
display:flex;gap:10px;justify-content:flex-end;
margin-top:12px;
}
.figure-actions a,.figure-actions button{
border:1px solid #e0e7ff;border-radius:8px;
background:#eef2ff;color:#4338ca;
padding:9px 13px;font-size:12px;cursor:pointer;
}
.notice{
padding:22px;border:1px solid #fed7aa;
background:#fff7ed;color:#9a3412;
border-radius:15px;margin:28px 0;line-height:1.7;
}
.modal{
display:none;position:fixed;inset:0;
z-index:1000;background:#0f172ae8;
align-items:center;justify-content:center;padding:30px;
}
.modal.open{display:flex}
.modal img{
max-width:95vw;max-height:88vh;
object-fit:contain;background:white;border-radius:10px;
}
.modal button{
position:absolute;right:20px;top:15px;
border:none;background:white;color:#172554;
padding:10px 15px;border-radius:10px;cursor:pointer;
}
footer{
text-align:center;color:var(--muted);
font-size:12px;padding:25px;
}
[hidden]{display:none!important}
@media(max-width:1100px){
.stats{grid-template-columns:repeat(2,1fr)}
}
@media(max-width:800px){
.sidebar{position:relative;width:100%;padding:15px}
.brand{margin-bottom:10px}
.nav-label,.online{display:none}
.nav-link{display:inline-flex;font-size:12px;padding:9px}
.main{margin-left:0;padding:15px}
.figures{grid-template-columns:1fr}
.hero h1{font-size:26px}
.hero{padding:25px}
}
@media(max-width:420px){
.stats{gap:10px}
.card{padding:15px}
.card strong{font-size:23px}
}
"""

(root / "static/css/analytics.css").write_text(
    css, encoding="utf-8"
)

# ==========================================
# OFFLINE DASHBOARD ICONS
# ==========================================

paths = {
    "home": '<path d="M3 10L12 3l9 7v11H3zM9 21v-7h6v7"/>',
    "chart": '<path d="M3 3v18h18M7 16v-4M12 16V7M17 16V4"/>',
    "grid": '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
    "shield": '<path d="M12 2L21 6v6c0 5-4 9-9 11-5-2-9-6-9-11V6zM7 12l3 3 7-7"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 4 18 4 18 0V5M3 12c0 4 18 4 18 0"/>',
    "layers": '<path d="M12 2L2 7l10 5 10-5zM2 12l10 5 10-5M2 17l10 5 10-5"/>',
    "activity": '<path d="M2 12h5l3-8 4 16 3-8h5"/>',
    "file": '<path d="M4 2h10l6 6v14H4zM14 2v6h6M8 13h8M8 17h8"/>'
}

def icon(name):
    return (
        '<svg class="icon" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" '
        'stroke-width="1.7" stroke-linecap="round" '
        'stroke-linejoin="round" aria-hidden="true">'
        + paths[name] + '</svg>'
    )

# ==========================================
# READ ACTUAL RESEARCH METRICS
# ==========================================

with open(
    root / "reports/final_model_comparison.csv",
    encoding="utf-8-sig"
) as f:
    metrics = list(csv.DictReader(f))

fusion = next(
    m for m in metrics
    if "fusion" in m["Model"].lower()
)

accuracy = float(fusion["Accuracy"]) * 100
records = int(float(fusion["Records"]))

rows = ""

for m in metrics:
    acc = float(m["Accuracy"]) * 100
    highlight = (
        ' class="highlight"'
        if "fusion" in m["Model"].lower()
        else ""
    )

    rows += f"""
    <tr{highlight}>
    <td>{m['Model']}</td>
    <td>{acc:.2f}%
    <div class="performance-bar">
    <i style="width:{acc:.4f}%"></i></div></td>
    <td>{float(m['Precision'])*100:.2f}%</td>
    <td>{float(m['Recall'])*100:.2f}%</td>
    <td>{float(m['Macro F1'])*100:.2f}%</td>
    <td>{float(m['ROC-AUC']):.6f}</td>
    </tr>
    """

# ==========================================
# DASHBOARD TEMPLATE
# ==========================================

html = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Research Intelligence | TruthGuard AI</title>
<link rel="icon" href="/static/favicon.svg">
<link rel="stylesheet" href="/static/css/analytics.css">
</head>
<body>

<aside class="sidebar">

<div class="brand">
<img src="/static/favicon.svg" alt="TruthGuard logo">
<div>TruthGuard<small>AI INTELLIGENCE</small></div>
</div>

<div class="nav-label">WORKSPACE</div>

<nav>
<a class="nav-link" href="/">@home@ News Detector</a>
<a class="nav-link active" href="/analytics">@chart@ Research Analytics</a>
<a class="nav-link" href="#performance">@activity@ Model Performance</a>
<a class="nav-link" href="#robustness">@shield@ Robustness Testing</a>
<a class="nav-link" href="#visualizations">@grid@ Research Figures</a>
<a class="nav-link" href="#methodology">@layers@ Methodology</a>
</nav>

<div class="online">
<span class="dot"></span> Local application online
</div>

</aside>

<main class="main">

<section class="hero">
<div class="eyebrow">ACADEMIC RESEARCH / EXPLAINABLE NLP</div>
<h1>Research Intelligence Dashboard</h1>
<p>Explore the experimental performance, robustness and
explainability of our transformer-based fake news
detection framework.</p>
<a href="/">@home@ Open News Detector</a>
</section>

<div class="stats">
<div class="card">
<div class="card-icon">@chart@</div>
<strong>__ACCURACY__%</strong>
<p>Hybrid test accuracy</p>
</div>

<div class="card">
<div class="card-icon">@database@</div>
<strong>__RECORDS__</strong>
<p>Filtered test articles</p>
</div>

<div class="card">
<div class="card-icon">@layers@</div>
<strong>4</strong>
<p>Evaluated models</p>
</div>

<div class="card">
<div class="card-icon">@activity@</div>
<strong>12</strong>
<p>Linguistic features</p>
</div>
</div>

<section id="performance">
<h2 class="section-title">@chart@ Model Performance</h2>
<div class="panel">
<table>
<thead><tr>
<th>Model</th><th>Accuracy</th>
<th>Fake Precision</th><th>Fake Recall</th>
<th>Macro F1</th><th>ROC-AUC</th>
</tr></thead>
<tbody>
__METRIC_ROWS__
</tbody>
</table>
</div>
</section>

<section id="robustness">
<h2 class="section-title">@shield@ Robustness Evaluation</h2>
<p>Paired Reuters marker-removal experiment on
100 internal test articles.</p>
<div class="panel">
<table>
<thead><tr>
<th>Model</th>
<th>Original accuracy</th>
<th>Modified accuracy</th>
<th>Prediction flips</th>
<th>Mean score change</th>
</tr></thead>
<tbody>
{% for r in robustness %}
<tr>
<td>{{ r.model }}</td>
<td>{{ "%.2f"|format(r.original_accuracy*100) }}%</td>
<td>{{ "%.2f"|format(r.modified_accuracy*100) }}%</td>
<td><span class="pill">{{ r.prediction_flips }}</span></td>
<td>{{ "%.4f"|format(r.mean_probability_change*100) }} pp</td>
</tr>
{% endfor %}
</tbody>
</table>
</div>
</section>

<section id="visualizations">
<h2 class="section-title">@grid@ Experimental Visualizations</h2>
<p>Select a category or click an image to enlarge it.</p>

<div class="filters">
<button class="filter active" data-filter="all">All Figures</button>
<button class="filter" data-filter="performance">Performance</button>
<button class="filter" data-filter="confusion">Confusion Matrices</button>
<button class="filter" data-filter="curves">ROC &amp; PR Curves</button>
<button class="filter" data-filter="dataset">Dataset &amp; Bias</button>
</div>

<div class="figures">
{% for figure in figures %}
<div class="figure" data-file="{{ figure.file }}">
<h3>{{ figure.title }}</h3>
<img src="{{ url_for('static',filename='research/'+figure.file) }}"
alt="{{ figure.title }}" loading="lazy">

<div class="figure-actions">
<button class="expand">Enlarge Figure</button>
<a href="{{ url_for('static',filename='research/'+figure.file) }}"
download>Download PNG</a>
</div>
</div>
{% endfor %}
</div>
</section>

<section id="methodology">
<h2 class="section-title">@layers@ Research Methodology</h2>
<div class="panel">
<h3>Explainable Decision-Level Fusion</h3>
<p>The framework combines predictions from a fine-tuned
BERT contextual classifier and a logistic regression
classifier using twelve engineered linguistic features.</p>
<p>A trained logistic regression meta-classifier combines
the two fake-class probabilities into the final prediction.</p>
<h3>Explainability</h3>
<p>Contextual token occlusion, linguistic feature
perturbation and fusion contribution analysis provide
insight into model behaviour.</p>
<h3>Experimental finding</h3>
<p>The hybrid classifier matches standalone BERT in
test accuracy while incorporating linguistic information.
It showed lower mean probability change during the
limited Reuters marker-removal experiment.</p>
</div>
</section>

<div class="notice">
<strong>Research limitations</strong>
<p>The system is a dataset-trained text classifier, not
an independent fact-checking service. High internal test
accuracy does not establish reliable real-world detection.
Publisher bias, near-duplicate articles and external
generalization remain limitations. The robustness
experiment only assesses one particular modification.</p>
</div>

<footer>
TruthGuard AI | Explainable Transformer-Based Fake News Detection
</footer>

</main>

<div class="modal" id="modal" role="dialog"
aria-label="Enlarged research figure">
<button id="close-modal">Close X</button>
<img id="modal-image" alt="Enlarged research figure">
</div>

<script>
const filters = document.querySelectorAll(".filter");
const figures = document.querySelectorAll(".figure");

function category(file){
    if(file.includes("confusion")) return "confusion";
    if(file.includes("curves")) return "curves";
    if(file.includes("dataset") || file.includes("bias"))
        return "dataset";
    return "performance";
}

filters.forEach(button=>{
    button.addEventListener("click",()=>{
        filters.forEach(b=>b.classList.remove("active"));
        button.classList.add("active");
        figures.forEach(figure=>{
            figure.hidden =
                button.dataset.filter !== "all" &&
                category(figure.dataset.file) !== button.dataset.filter;
        });
    });
});

const modal = document.getElementById("modal");

function openFigure(img){
    document.getElementById("modal-image").src = img.src;
    modal.classList.add("open");
}

figures.forEach(figure=>{
    const img = figure.querySelector("img");
    img.addEventListener("click",()=>openFigure(img));
    figure.querySelector(".expand").addEventListener(
        "click",()=>openFigure(img)
    );
});

function closeFigure(){modal.classList.remove("open")}

document.getElementById("close-modal").onclick = closeFigure;

modal.addEventListener("click",e=>{
    if(e.target === modal) closeFigure();
});

document.addEventListener("keydown",e=>{
    if(e.key === "Escape") closeFigure();
});
</script>

</body>
</html>
"""

for name in paths:
    html = html.replace("@" + name + "@", icon(name))

html = html.replace("__ACCURACY__", f"{accuracy:.2f}")
html = html.replace("__RECORDS__", f"{records:,}")
html = html.replace("__METRIC_ROWS__", rows)

(root / "templates/analytics.html").write_text(
    html, encoding="utf-8"
)

# Copy the real generated figures.

destination = root / "static/research"
destination.mkdir(parents=True, exist_ok=True)

for image in (root / "reports/figures").glob("*.png"):
    shutil.copy2(image, destination / image.name)

# ==========================================
# PROJECT INSTRUCTION FILE
# ==========================================

instructions = """
# TruthGuard AI - Complete Project Instructions

## Project Title

An Explainable Transformer-Based Framework for Fake
News Detection Using Contextual Text Representations
and Linguistic Features.

## 1. Opening the project

Open the truthguard_ai folder in Visual Studio Code.
Open a PowerShell terminal.

Activate the existing virtual environment:

    .\\venv\\Scripts\\Activate.ps1

If it is already activated, skip this command.

## 2. Starting the application

Run:

    python app_decision.py

The existing trained models will be loaded.
No model training is required.

## 3. Application links

News Detector:
http://127.0.0.1:5000

Research Analytics Dashboard:
http://127.0.0.1:5000/analytics

The server must be running before opening either URL.

## 4. Using the News Detector

1. Open the News Detector URL.
2. Enter the headline.
3. Paste the article content.
4. Click Analyse article.
5. Review the predicted class and model score.
6. Review influential words and linguistic contributions.
7. Review the decision fusion contributions.

Sample inputs are available in DEMO_ARTICLES.md.

## 5. Using the Research Dashboard

1. Open the Research Analytics URL.
2. Review model performance.
3. Review robustness results.
4. Filter the research figures by category.
5. Click any figure to enlarge it.
6. Download figures using the Download PNG button.

## 6. Stopping the application

Press Ctrl+C in the terminal running the server.

## 7. Research results

Final filtered test records: 5793.

TF-IDF accuracy: 98.74%.
Linguistic classifier accuracy: 86.17%.
BERT accuracy: 99.95%.
Decision fusion accuracy: 99.95%.

The proposed model matches BERT test accuracy.
It does not demonstrate superior test accuracy.

## 8. Model files

models/bert_only_model.pt
models/bert_tokenizer/
models/linguistic_logistic_model.joblib
models/decision_fusion_model.joblib
models/tfidf_logistic_model.joblib
models/tfidf_vectorizer.joblib

Do not delete or retrain these models for demonstration.

## 9. Research files

reports/all_models_test_metrics.json
reports/all_models_test_predictions.csv
reports/final_model_comparison.csv
reports/robustness_metrics.json
reports/robustness_comparison.csv
reports/split_integrity_audit.json
reports/figures/

## 10. Optional research commands

Evaluate existing models:

    python evaluate_all_models.py

Regenerate research figures:

    python generate_research_figures.py

Repeat robustness experiment:

    python evaluate_robustness.py

Audit dataset splits:

    python audit_split_integrity.py

These commands are not necessary for launching the app.

## 11. Troubleshooting

Website not opening:
Ensure app_decision.py is running.

Port 5000 already in use:
Stop the other running server before starting again.

Old interface appearing:
Press Ctrl+F5 in the browser.

Model not found:
Check that the models folder is intact and that the
terminal is opened inside truthguard_ai.

Slow internet:
The application uses local models and offline assets.
Model files and the cached BERT configuration must
remain available.

Flask development server warning:
This is not a prediction error. Waitress can be used
instead, if already installed and configured.

## 12. Research limitations

The application predicts learned textual patterns.
It does not independently verify factual claims.

The dataset has substantial publisher-label association.
The 100-article marker-removal experiment does not prove
external generalization.

Model probabilities are not guaranteed to be calibrated
probabilities of factual truth.

## 13. Recommended demonstration sequence

1. Start the server.
2. Open the News Detector.
3. Test an actual dataset article.
4. Explain the prediction and linguistic features.
5. Show the fusion contribution analysis.
6. Open the Research Analytics Dashboard.
7. Explain model comparisons and confusion matrices.
8. Show the robustness experiment.
9. Discuss limitations.
"""

(root / "PROJECT_INSTRUCTIONS.md").write_text(
    instructions.strip(),
    encoding="utf-8"
)

# ==========================================
# ACTUAL DATASET DEMONSTRATION ARTICLES
# ==========================================

import pandas as pd

test = pd.read_csv(root / "data/splits/test.csv")
predictions = pd.read_csv(
    root / "reports/all_models_test_predictions.csv"
)

demo = [
    "# TruthGuard AI - Demonstration Articles",
    "",
    "Copy the headline and article body separately.",
    "",
    "The first six examples are actual dataset records.",
    "Expected labels refer to dataset annotations,",
    "not independent verification of factual truth.",
    "These are demonstration examples, not a new test set.",
    ""
]

valid = test.loc[
    predictions["original_test_row"].to_numpy()
].copy()

for label in ["real", "fake"]:

    samples = valid[
        valid["label"] == label
    ].sample(3, random_state=42)

    for number, (_, row) in enumerate(
        samples.iterrows(), 1
    ):
        demo.extend([
            "## Dataset " + label.upper() +
            " Article " + str(number),
            "",
            "Expected dataset label: " + label.upper(),
            "",
            "**Headline:**",
            "",
            str(row["title"]),
            "",
            "**Article content:**",
            "",
            str(row["text"]),
            "",
            "---",
            ""
        ])

demo.extend([
    "## Additional Out-of-Domain Examples",
    "",
    "The following examples are manually written.",
    "They are not records from the research dataset.",
    "Their predictions may be incorrect.",
    "",
    "### Example 7 - Established scientific fact",
    "",
    "**Headline:**",
    "",
    "Earth revolves around the Sun",
    "",
    "**Article content:**",
    "",
    "Earth travels around the Sun in approximately "
    "365.25 days. Earth's axial tilt causes seasonal "
    "variations as the planet moves along its orbit.",
    "",
    "Factual status: True.",
    "",
    "### Example 8 - Deliberately false test claim",
    "",
    "**Headline:**",
    "",
    "Scientists discover that Earth has two Suns",
    "",
    "**Article content:**",
    "",
    "An imaginary report claims that Earth revolves "
    "around two Suns and that astronomers have hidden "
    "the second star for centuries. This claim "
    "contradicts established astronomical observations.",
    "",
    "Factual status: False central claim. The text "
    "also contains a corrective statement.",
    "",
    "### Example 9 - Unverified claim",
    "",
    "**Headline:**",
    "",
    "New technology could change global transportation",
    "",
    "**Article content:**",
    "",
    "An unidentified company reportedly plans to "
    "introduce a transportation technology next year. "
    "No independently verified specifications or "
    "official announcement have been provided.",
    "",
    "Factual status: Unverified hypothetical scenario.",
    "",
    "Do not present predictions for these examples "
    "as evidence of external test accuracy."
])

(root / "DEMO_ARTICLES.md").write_text(
    "\n".join(demo), encoding="utf-8"
)

print("=" * 60)
print("TRUTHGUARD AI FINAL UPGRADE COMPLETED")
print("=" * 60)
print("Modern research dashboard installed.")
print("Offline SVG icons added.")
print("Graph filters and enlargement enabled.")
print("Research figures copied:",
      len(list(destination.glob("*.png"))))
print("PROJECT_INSTRUCTIONS.md created.")
print("DEMO_ARTICLES.md created.")
print("Existing models preserved.")
print("Backup:", backup)
print("=" * 60)
