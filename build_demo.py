"""Refresh embedded data without a browser-side fetch."""
from pathlib import Path
import json

root = Path(__file__).resolve().parent
page = root / "docs/index.html"
start = '<script type="application/json" id="data">'
before, rest = page.read_text(encoding="utf-8").split(start)
_, after = rest.split("</script>", 1)
data = json.loads((root / "faq.json").read_text(encoding="utf-8"))
payload = json.dumps(data, ensure_ascii=False, indent=2).replace("<", r"\u003c")
page.write_text(before + start + payload + "</script>" + after, encoding="utf-8")
