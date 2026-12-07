from pathlib import Path
import shutil
from datetime import datetime

root = Path.cwd()

backup = root / (
    "dashboard_backup_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

backup.mkdir(exist_ok=True)

for name in ["app_decision.py", "templates/index.html"]:
    target = backup / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / name, target)

destination = root / "static/research"
destination.mkdir(parents=True, exist_ok=True)

for image in (root / "reports/figures").glob("*.png"):
    shutil.copy2(image, destination / image.name)

backend = root / "app_decision.py"
code = backend.read_text(encoding="utf-8-sig")

route = '''

@app.route("/analytics")
def research_analytics():
    import json
    from pathlib import Path
    from flask import render_template

    folder = Path(app.static_folder) / "research"

    figures = [
        {"file": p.name,
         "title": p.stem[3:].replace("_", " ").title()}
        for p in sorted(folder.glob("*.png"))
    ]

    path = Path(app.root_path) / "reports/robustness_metrics.json"
    robustness = json.loads(
        path.read_text(encoding="utf-8")
    )["results"] if path.exists() else []

    return render_template(
        "analytics.html",
        figures=figures,
        robustness=robustness
    )

'''

if '"/analytics"' not in code:
    position = code.rfind("if __name__")

    if position == -1:
        raise RuntimeError("Startup block not found")

    code = code[:position] + route + code[position:]
    compile(code, str(backend), "exec")
    backend.write_text(code, encoding="utf-8")

html = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Research Analytics | TruthGuard AI</title>
<link rel="icon" href="/static/favicon.svg">
<style>
*{box-sizing:border-box}
body{
margin:0;background:#f4f7fc;color:#172554;
font-family:Segoe UI,Arial,sans-serif
}
header{
background:#172554;color:white;padding:22px 5%;
display:flex;justify-content:space-between;
align-items:center;flex-wrap:wrap;gap:15px
}
header a{
color:white;text-decoration:none;
background:#ffffff20;padding:12px 20px;border-radius:10px
}
main{max-width:1400px;margin:auto;padding:35px 25px}
h1{font-size:38px;margin-bottom:8px}
.subtitle{color:#64748b}
.stats{
display:grid;
grid-template-columns:repeat(auto-fit,minmax(180px,1fr));
gap:18px;margin:30px 0
}
.card,.figure,.table-box{
background:white;border:1px solid #e2e8f0;
border-radius:18px;padding:24px;
box-shadow:0 8px 25px #17255408
}
.card strong{font-size:32px;color:#4f46e5}
.card p{color:#64748b;margin-bottom:0}
.figures{
display:grid;
grid-template-columns:repeat(auto-fit,minmax(min(100%,450px),1fr));
gap:22px
}
.figure img{width:100%;border-radius:8px}
.figure a{color:#4f46e5;text-decoration:none}
.table-box{overflow-x:auto;margin:25px 0}
table{width:100%;border-collapse:collapse}
th,td{padding:14px;text-align:left;border-bottom:1px solid #e2e8f0}
th{background:#eef2ff}
.notice{
background:#fff7ed;border:1px solid #fed7aa;
padding:20px;border-radius:14px;color:#9a3412;
margin:30px 0;line-height:1.6
}
footer{text-align:center;padding:30px;color:#64748b}
</style>
</head>
<body>
<header>
<strong>TRUTHGUARD AI | RESEARCH ANALYTICS</strong>
<a href="/">Back to News Detector</a>
</header>

<main>
<h1>Research Analytics Dashboard</h1>
<p class="subtitle">Explainable Transformer-Based Fake News Detection</p>

<div class="stats">
<div class="card"><strong>99.95%</strong><p>Hybrid Test Accuracy</p></div>
<div class="card"><strong>5,793</strong><p>Filtered Test Articles</p></div>
<div class="card"><strong>4</strong><p>Evaluated Models</p></div>
<div class="card"><strong>12</strong><p>Linguistic Features</p></div>
</div>

<h2>Comparative Model Performance</h2>
<div class="table-box">
<table>
<tr><th>Model</th><th>Accuracy</th><th>Macro F1</th></tr>
<tr><td>TF-IDF + LR</td><td>98.74%</td><td>98.73%</td></tr>
<tr><td>Linguistic + LR</td><td>86.17%</td><td>86.01%</td></tr>
<tr><td>BERT</td><td>99.95%</td><td>99.95%</td></tr>
<tr><td>Proposed Fusion</td><td>99.95%</td><td>99.95%</td></tr>
</table>
</div>

<h2>Robustness Evaluation</h2>
<p>Paired publisher-marker removal on 100 test articles.</p>
<div class="table-box">
<table>
<tr>
<th>Model</th><th>Original Accuracy</th>
<th>Modified Accuracy</th><th>Prediction Flips</th>
</tr>
{% for r in robustness %}
<tr>
<td>{{ r.model }}</td>
<td>{{ "%.2f"|format(r.original_accuracy * 100) }}%</td>
<td>{{ "%.2f"|format(r.modified_accuracy * 100) }}%</td>
<td>{{ r.prediction_flips }}</td>
</tr>
{% endfor %}
</table>
</div>

<h2>Experimental Visualizations</h2>
<div class="figures">
{% for figure in figures %}
<div class="figure">
<h3>{{ figure.title }}</h3>
<img src="{{ url_for('static', filename='research/' + figure.file) }}"
alt="{{ figure.title }}" loading="lazy">
<a href="{{ url_for('static', filename='research/' + figure.file) }}"
download>Download Figure</a>
</div>
{% endfor %}
</div>

<div class="notice">
<strong>Research Limitation:</strong>
High internal test accuracy does not establish real-world
fact-checking reliability. Publisher bias and external
generalization remain important limitations.
</div>
</main>
<footer>TruthGuard AI | Academic NLP Research Project</footer>
</body>
</html>
"""

(root / "templates/analytics.html").write_text(
    html, encoding="utf-8"
)

index = root / "templates/index.html"
content = index.read_text(encoding="utf-8-sig")

if 'href="/analytics"' not in content:
    link = '''
    <div style="text-align:center;padding:18px">
    <a href="/analytics"
    style="display:inline-block;background:#4f46e5;
    color:white;padding:13px 24px;border-radius:12px;
    text-decoration:none;font-weight:600">
    Research Analytics Dashboard &#8594;
    </a></div>
    '''

    content = content.replace("</header>", "</header>" + link, 1)
    index.write_text(content, encoding="utf-8")

print("RESEARCH ANALYTICS DASHBOARD INSTALLED")
print("Research figures copied:",
      len(list(destination.glob("*.png"))))
print("Original files backed up:", backup)
print("All trained models preserved.")
print("Open http://127.0.0.1:5000/analytics")
