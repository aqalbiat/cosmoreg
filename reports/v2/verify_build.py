"""Check build diagnostics, figure references, source hashes, and contribution labels."""
from pathlib import Path
import hashlib
import json
import re

here = Path(__file__).resolve().parent
log = (here / 'report.log').read_text(errors='replace')
tex = (here / 'report.tex').read_text()
bad = [line for line in log.splitlines() if re.search(
    r'^!|undefined|Overfull|LaTeX Warning|LaTeX Font Warning|Missing character|^.*Error:', line)]
figures = re.findall(r'\\fig\{([^}]+)\}', tex)
missing = [name for name in figures if not (here / 'figures' / name).is_file()]
manifest = json.loads((here / 'source_manifest.json').read_text())
hash_failures = [item['local'] for item in manifest if
    hashlib.sha256((here / item['local']).read_bytes()).hexdigest() != item['sha256']]
contributors = ['Aman', 'Meirzhan', 'Darkhan', 'Danial', 'Alen', 'Yeradil']
assert all(name in tex for name in contributors)
pdf = here / 'report.pdf'
result = dict(passed=not (bad or missing or hash_failures), diagnostics=bad,
    missing_figures=missing, hash_failures=hash_failures, figure_count=len(figures),
    evidence_files=len(manifest), pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
    pages=int(re.search(r'Output written on report.pdf \((\d+) pages?', log).group(1)),
    underfull_boxes=len(re.findall('Underfull', log)))
(here / 'build_verification.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
raise SystemExit(0 if result['passed'] else 1)
