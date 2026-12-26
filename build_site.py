"""Rebuild index.html after changing any .py file:   python build_site.py
It copies the Python files and a saved base-case run into the page."""
import json
import web
files = ['model.py', 'inputs.py', 'web.py', 'run.py', 'checks.py', 'README.md', 'build_site.py']
safe = lambda s: s.replace('<', '\\u003c')
page = open('site_template.html', encoding='utf-8').read()
# base results first: the copied files mention both markers themselves
page = page.replace('/*BASE*/', safe(web.run()), 1).replace('/*FILES*/', safe(json.dumps({f: open(f, encoding='utf-8').read() for f in files})), 1)
open('index.html', 'w', encoding='utf-8').write(page); print('index.html rebuilt', len(page)//1024, 'KB')
