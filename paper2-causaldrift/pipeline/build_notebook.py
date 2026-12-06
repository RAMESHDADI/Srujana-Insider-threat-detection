import json, glob, os, sys
cells = []
files = sorted(glob.glob('/home/claude/nb2/cells/*'))
names = sorted({os.path.basename(f).split('.')[0] for f in files})
for n in names:
    for ext, typ in [('.md', 'markdown'), ('.py', 'code')]:
        p = f'/home/claude/nb2/cells/{n}{ext}'
        if os.path.exists(p):
            src = open(p).read().rstrip('\n')
            c = {"cell_type": typ, "metadata": {}, "source": src.splitlines(keepends=True)}
            if typ == 'code':
                c.update(execution_count=None, outputs=[])
            cells.append(c)
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}, "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
out = sys.argv[1]
json.dump(nb, open(out, 'w'), indent=1)
# also a flat script for testing
with open(out.replace('.ipynb', '_flat.py'), 'w') as fh:
    for c in cells:
        if c['cell_type'] == 'code':
            fh.write(''.join(c['source']) + '\n\n')
print('cells:', len(cells))
