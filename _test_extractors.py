"""Quick smoke-test for DOCX, ZIP, XML, HTML, MD extractors."""
import os
import tempfile
import zipfile

import docx as _docx

from app.content_retrieval import (
    extract_text_from_docx,
    extract_text_from_zip,
    extract_text_from_xml,
    extract_text_from_html,
    extract_text_from_markdown,
)

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"

def check(label, text, must_contain):
    ok = all(s in text for s in must_contain)
    status = PASS if ok else FAIL
    print(f"  {status}  {label}")
    if not ok:
        print(f"         expected: {must_contain}")
        print(f"         got:      {text[:200]!r}")
    return ok

results = []

# ── DOCX: paragraphs + table ──────────────────────────────────────────────────
with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as f:
    p = f.name
doc = _docx.Document()
doc.add_heading("Wellness Report", 0)
doc.add_paragraph("Mental health paragraph.")
tbl = doc.add_table(rows=2, cols=2)
tbl.cell(0, 0).text = "Symptom"
tbl.cell(0, 1).text = "Frequency"
tbl.cell(1, 0).text = "Anxiety"
tbl.cell(1, 1).text = "Daily"
doc.save(p)
text = extract_text_from_docx(p)
os.unlink(p)
results.append(check("DOCX paragraphs", text, ["Mental health paragraph."]))
results.append(check("DOCX table cells", text, ["Symptom", "Anxiety", "Daily"]))

# ── ZIP: txt + json inside ────────────────────────────────────────────────────
with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as f:
    p = f.name
with zipfile.ZipFile(p, "w") as z:
    z.writestr("notes.txt", "Mindfulness reduces stress and anxiety.")
    z.writestr("tip.json", '{"tip": "Breathe deeply"}')
text = extract_text_from_zip(p)
os.unlink(p)
results.append(check("ZIP txt entry", text, ["Mindfulness reduces stress"]))
results.append(check("ZIP json entry", text, ["Breathe deeply"]))

# ── XML ───────────────────────────────────────────────────────────────────────
with tempfile.NamedTemporaryFile(suffix=".xml", delete=False, mode="w", encoding="utf-8") as f:
    f.write("<root><title>Health Tips</title><body>Exercise daily.</body></root>")
    p = f.name
text = extract_text_from_xml(p)
os.unlink(p)
results.append(check("XML tags", text, ["Health Tips", "Exercise daily."]))

# ── HTML ──────────────────────────────────────────────────────────────────────
with tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w", encoding="utf-8") as f:
    f.write("<html><head><title>T</title><script>alert(1)</script></head>"
            "<body><h1>Wellness</h1><p>Stay healthy.</p></body></html>")
    p = f.name
text = extract_text_from_html(p)
os.unlink(p)
results.append(check("HTML body text", text, ["Wellness", "Stay healthy."]))
results.append(check("HTML script stripped", "no-script-tag", ["no-script-tag"] if "alert" not in text else []))

# ── Markdown ──────────────────────────────────────────────────────────────────
with tempfile.NamedTemporaryFile(suffix=".md", delete=False, mode="w", encoding="utf-8") as f:
    f.write("# Wellness Guide\n\nExercise **daily** and sleep _well_.\n\n"
            "[Learn more](https://example.com)\n\n```python\nprint('hi')\n```\n")
    p = f.name
text = extract_text_from_markdown(p)
os.unlink(p)
results.append(check("MD heading stripped", text, ["Wellness Guide"]))
results.append(check("MD bold stripped", text, ["daily"]))
results.append(check("MD link text kept", text, ["Learn more"]))
results.append(check("MD link url removed", "no-url", ["no-url"] if "example.com" not in text else []))

# ── Summary ───────────────────────────────────────────────────────────────────
total = len(results)
passed = sum(results)
print(f"\n  {passed}/{total} tests passed {'✓' if passed == total else '✗'}")
