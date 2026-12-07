"""
Converts REPORT.md to a nicely formatted HTML file
that can be opened in Word and saved as .docx
"""
import markdown2

with open('REPORT.md', encoding='utf-8') as f:
    md_content = f.read()

html_content = markdown2.markdown(
    md_content,
    extras=['tables', 'fenced-code-blocks', 'header-ids']
)

full_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  body {{ font-family: Arial, sans-serif; max-width: 900px;
          margin: 40px auto; line-height: 1.6; color: #222; }}
  h1   {{ color: #1a1a2e; border-bottom: 3px solid #1a1a2e; padding-bottom: 8px; }}
  h2   {{ color: #16213e; border-bottom: 1px solid #ccc; padding-bottom: 4px; }}
  h3   {{ color: #0f3460; }}
  table {{ border-collapse: collapse; width: 100%; margin: 16px 0; }}
  th    {{ background: #1a1a2e; color: white; padding: 10px; text-align: left; }}
  td    {{ border: 1px solid #ddd; padding: 8px; }}
  tr:nth-child(even) {{ background: #f9f9f9; }}
  code  {{ background: #f4f4f4; padding: 2px 6px; border-radius: 3px; }}
  pre   {{ background: #f4f4f4; padding: 16px; border-radius: 6px;
           overflow-x: auto; }}
  blockquote {{ border-left: 4px solid #1a1a2e; margin: 0;
                padding-left: 16px; color: #555; }}
</style>
</head>
<body>
{html_content}
</body>
</html>"""

with open('REPORT.html', 'w', encoding='utf-8') as f:
    f.write(full_html)

print("REPORT.html created successfully!")
print("Now open REPORT.html in your browser,")
print("then File > Print > Save as PDF  OR  open in Word directly.")
