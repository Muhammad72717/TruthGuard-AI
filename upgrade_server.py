from pathlib import Path
import re
import shutil

p = Path("app_decision.py")
code = p.read_text(encoding="utf-8-sig")

updated, count = re.subn(
    r'(?m)^([ \t]*)app\.run\([^\n]*\)[ \t]*$',
    lambda m: (
        m.group(1) + 'from waitress import serve\n'
        + m.group(1) + 'print("TruthGuard AI server running at http://127.0.0.1:5000")\n'
        + m.group(1) + 'serve(app, host="127.0.0.1", port=5000, threads=4)'
    ),
    code
)

if count != 1:
    raise RuntimeError("Expected one Flask server startup line.")

compile(updated, str(p), "exec")

shutil.copy2(p, "app_decision_flask_backup.py")
p.write_text(updated, encoding="utf-8")

print("Waitress server configured successfully.")
print("Existing AI models preserved.")
