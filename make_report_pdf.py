"""Render report_draft.md to the submission PDF via HTML/CSS (WeasyPrint)."""
import sys
import markdown
from weasyprint import HTML

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: "Noto Sans CJK JP", sans-serif; font-size: 10.5pt;
       line-height: 1.65; color: #1a1a1a; }
h1 { font-size: 19pt; margin-bottom: 2mm; }
h2 { font-size: 13.5pt; margin-top: 7mm; border-bottom: 1px solid #ccd; padding-bottom: 1mm; }
h3 { font-size: 11.5pt; }
table { border-collapse: collapse; margin: 3mm 0; font-size: 9.5pt; }
th, td { border: 0.5pt solid #999; padding: 1.2mm 2mm; text-align: left; }
th { background: #e8eef4; }
pre { background: #f4f6f8; padding: 3mm; font-size: 8.5pt; line-height: 1.45;
      white-space: pre-wrap; }
code { font-family: "Noto Sans CJK JP", monospace; }
"""

def build(src="report_draft.md", out="PAI応用2最終課題_TakaokaKazuhiro.pdf"):
    md = open(src, encoding="utf-8").read()
    html_body = markdown.markdown(md, extensions=["tables", "fenced_code"])
    html = (f"<!DOCTYPE html><html lang='ja'><head><meta charset='utf-8'>"
            f"<title>Autonomous Physical AI Simulation</title>"
            f"<style>{CSS}</style></head><body>{html_body}</body></html>")
    HTML(string=html).write_pdf(out)
    print(f"wrote {out}")

if __name__ == "__main__":
    build(*sys.argv[1:])
