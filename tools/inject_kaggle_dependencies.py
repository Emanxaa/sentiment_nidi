import nbformat
from pathlib import Path

dep_code = """# =====================================================
# 1. DEPENDENCY PINNING & GPU ENVIRONMENT SETUP (KAGGLE)
# =====================================================
!pip uninstall -y torchao
!pip install --force-reinstall --no-deps "transformers==4.46.3" "peft==0.13.2" "tokenizers==0.20.3" "huggingface-hub==0.26.5"

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
"""

deploy_dir = Path("kaggle_deploy")
for nb_path in deploy_dir.glob("*/*.ipynb"):
    nb = nbformat.read(nb_path, as_version=4)
    # Check if already injected
    already = any("transformers==4.46.3" in c.source for c in nb.cells if c.cell_type == "code")
    if not already:
        new_cell = nbformat.v4.new_code_cell(dep_code)
        idx = 1 if (len(nb.cells) > 0 and nb.cells[0].cell_type == "markdown") else 0
        nb.cells.insert(idx, new_cell)
        with open(nb_path, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)
        print(f"Inserted dependency pinning into {nb_path}")
    else:
        print(f"Already present in {nb_path}")
print("Injection complete!")
