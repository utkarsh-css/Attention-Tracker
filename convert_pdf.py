import os
import sys
import subprocess

try:
    import markdown
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "markdown"])
    import markdown

md_path = r"f:\Major_Project\Appendix.md"
html_path = r"f:\Major_Project\Appendix.html"
pdf_path = r"f:\Major_Project\Appendix.pdf"

with open(md_path, 'r', encoding='utf-8') as f:
    text = f.read()

html_content = markdown.markdown(text, extensions=['fenced_code'])

html_template = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <style>
        body {{ font-family: Arial, sans-serif; line-height: 1.6; margin: 40px; }}
        pre {{ background: #f4f4f4; padding: 10px; border-radius: 5px; white-space: pre-wrap; word-wrap: break-word; font-size: 10px; }}
        code {{ font-family: Consolas, monospace; }}
        h1, h2 {{ color: #333; }}
    </style>
</head>
<body>
{html_content}
</body>
</html>
"""

with open(html_path, 'w', encoding='utf-8') as f:
    f.write(html_template)

edge_path = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
if not os.path.exists(edge_path):
    print("Edge not found at default location.")
else:
    print("Converting HTML to PDF via Edge...")
    cmd = [
        edge_path,
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        f"--print-to-pdf={pdf_path}",
        f"file:///{html_path.replace(chr(92), '/')}"
    ]
    subprocess.run(cmd, check=True)
    print(f"Successfully generated {pdf_path}")
