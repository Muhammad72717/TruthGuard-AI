from pathlib import Path
import shutil
from datetime import datetime

root = Path.cwd()
backup = root / ("ui_backup_" + datetime.now().strftime("%Y%m%d_%H%M%S"))

files = [
    "templates/index.html",
    "static/css/style.css",
    "static/js/app.js",
    "app_decision.py"
]

for name in files:
    source = root / name
    if not source.is_file():
        raise FileNotFoundError(source)

for name in files:
    source = root / name
    target = backup / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)

print("Backup created:", backup)

favicon = root / "static/favicon.svg"

favicon.write_text("""
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
<rect width="64" height="64" rx="16" fill="#3155e7"/>
<path d="M32 10L49 17V31C49 43 41 50 32 55C23 50 15 43 15 31V17Z"
fill="none" stroke="white" stroke-width="4"/>
<path d="M23 32L29 38L41 25" fill="none"
stroke="white" stroke-width="4" stroke-linecap="round"/>
</svg>
""", encoding="utf-8")

html_path = root / "templates/index.html"
html = html_path.read_text(encoding="utf-8")

icons = {
    "News analysis": "file-text",
    "Analysis results": "chart",
    "Influential text segments": "brain",
    "Linguistic feature profile": "activity"
}

paths = {
    "file-text": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M8 13h8M8 17h8"/>',
    "chart": '<path d="M3 3v18h18M7 16v-4M12 16V7M17 16V4"/>',
    "brain": '<circle cx="12" cy="12" r="9"/><path d="M12 3v18M7 8l5 4 5-4M7 16l5-4 5 4"/>',
    "activity": '<path d="M2 12h5l3-8 4 16 3-8h5"/>'
}

def icon(name):
    return (
        '<svg class="tg-icon" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="1.8" '
        'stroke-linecap="round" stroke-linejoin="round">'
        + paths[name] + '</svg>'
    )

for title, name in icons.items():
    html = html.replace(
        ">" + title + "<",
        ">" + icon(name) + title + "<"
    )

html = html.replace(
    "</head>",
    '<link rel="icon" type="image/svg+xml" href="/static/favicon.svg"></head>'
)

html = html.replace(
    '<span class="brand-icon">',
    '<span class="brand-icon" style="background:none">'
)

html = html.replace(
    '</header>',
    '</header><div class="tg-status">'
    '<span class="tg-dot"></span> All AI models ready'
    '<span> | BERT + Linguistic Intelligence + XAI</span></div>'
)

html_path.write_text(html, encoding="utf-8")

css_path = root / "static/css/style.css"

with css_path.open("a", encoding="utf-8") as f:
    f.write("""
/* TruthGuard AI Premium UI Upgrade */

body {
    background: radial-gradient(
        ellipse at top right,
        #e0e7ff 0%,
        #f4f7fc 45%,
        #f8fafc 100%
    );
    color: #101828;
}

.topbar {
    background: rgba(255,255,255,.94);
    border-bottom: 1px solid #dbe3f0;
    backdrop-filter: blur(16px);
}

.tg-status {
    text-align: center;
    padding: 12px;
    background: #eef2ff;
    color: #3155e7;
    font-size: 12px;
    font-weight: 600;
}

.tg-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    margin-right: 8px;
    border-radius: 50%;
    background: #10b981;
    box-shadow: 0 0 10px #10b981;
}

.tg-icon {
    width: 20px;
    height: 20px;
    vertical-align: middle;
    margin-right: 9px;
    color: #3155e7;
}

.hero h1 span {
    background: linear-gradient(120deg,#3155e7,#7c3aed);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}

.panel {
    border: 1px solid #e1e7f2;
    border-radius: 24px;
    background: rgba(255,255,255,.98);
    box-shadow: 0 18px 55px rgba(30,64,175,.08);
    transition: box-shadow .25s ease;
}

.panel:hover {
    box-shadow: 0 22px 60px rgba(30,64,175,.13);
}

input, textarea {
    border-radius: 14px !important;
    transition: all .2s ease;
}

input:focus, textarea:focus {
    outline: none;
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 4px #6366f11a;
}

#analyse {
    background: linear-gradient(120deg,#3155e7,#7047eb);
    color: white;
    border: none;
    border-radius: 13px;
    padding: 14px 24px;
    box-shadow: 0 8px 20px #3155e740;
    cursor: pointer;
    transition: transform .2s, box-shadow .2s;
}

#analyse:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 25px #3155e755;
}

#analyse:disabled {
    opacity: .65;
    cursor: wait;
}

.result-banner {
    background: linear-gradient(135deg,#ecfdf5,#d1fae5);
    border: 1px solid #a7f3d0;
    border-radius: 18px;
}

.result-banner.fake-result {
    background: linear-gradient(135deg,#fff1f2,#fee2e2);
    border-color: #fecaca;
}

.bar {
    height: 10px !important;
    border-radius: 20px;
    overflow: hidden;
}

.bar i {
    background: linear-gradient(90deg,#059669,#34d399);
    transition: width .65s ease;
}

.bar.fake i {
    background: linear-gradient(90deg,#dc2626,#fb7185);
}

.token {
    display: inline-block;
    border: 1px solid #dbe4ff;
    border-radius: 9px;
    background: #eef2ff;
    padding: 8px 12px;
    margin: 3px;
    transition: transform .2s;
}

.token:hover {
    transform: translateY(-2px);
}

.feature {
    padding: 14px !important;
    border-radius: 12px !important;
    border: 1px solid #e2e8f0;
    background: #f8faff;
}

#fusion-details {
    background: #f5f7ff;
    border: 1px solid #dce3ff;
    border-radius: 16px;
    padding: 20px;
    margin: 20px 0;
}

#fusion-details p {
    padding: 9px 12px;
    background: white;
    border-radius: 8px;
    border: 1px solid #e5e7eb;
    margin: 8px 0;
}

.warning {
    border-radius: 12px !important;
}

@media(max-width:768px) {
    .tg-status {
        font-size: 10px;
    }

    .panel {
        border-radius: 16px;
    }
}
""")

backend = root / "app_decision.py"
code = backend.read_text(encoding="utf-8")

if "/favicon.ico" not in code:
    route = """

@app.route("/favicon.ico")
def truthguard_favicon():
    from flask import send_from_directory
    return send_from_directory(
        app.static_folder,
        "favicon.svg",
        mimetype="image/svg+xml"
    )

"""
    position = code.rfind("if __name__")
    if position == -1:
        raise RuntimeError("Cannot locate Flask startup block")
    code = code[:position] + route + code[position:]
    compile(code, str(backend), "exec")
    backend.write_text(code, encoding="utf-8")

print("=" * 55)
print("TRUTHGUARD AI UI UPGRADE COMPLETED")
print("Offline SVG icons added.")
print("Premium styling added.")
print("Favicon route configured.")
print("Existing trained models untouched.")
print("Backup:", backup)
print("=" * 55)
