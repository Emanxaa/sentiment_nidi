import nbformat
from pathlib import Path

ks = {
    'display_name': 'Python 3',
    'language': 'python',
    'name': 'python3'
}
lang = {
    'name': 'python',
    'version': '3.10.12'
}

for folder in ['kaggle_deploy', 'notebooks', 'script_thesis']:
    for p in Path(folder).glob('**/*.ipynb'):
        nb = nbformat.read(p, as_version=4)
        nb.metadata['kernelspec'] = ks
        nb.metadata['language_info'] = lang
        with open(p, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        print(f'Fixed kernelspec in {p}')
print('All notebooks updated with valid kernelspec!')
