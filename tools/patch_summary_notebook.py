import nbformat

for path in ['notebooks/13_summary_model.ipynb', 'script_thesis/13_summary_model.ipynb']:
    nb = nbformat.read(path, as_version=4)
    modified = False
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type == 'code' and 'df_crosscheck' in cell.source:
            target = "f1_vals = [row['1:1:1 F1 (%)'], row['6:3:1 F1 (%)'], row['8:1:1 F1 (%)']]"
            replacement = (
                "f1_111 = row['1:1:1 Test F1 (%)'] if '1:1:1 Test F1 (%)' in row else row.get('1:1:1 F1 (%)', 0.0)\n"
                "    f1_631 = row['6:3:1 Test F1 (%)'] if '6:3:1 Test F1 (%)' in row else row.get('6:3:1 F1 (%)', 0.0)\n"
                "    f1_811 = row['8:1:1 Test F1 (%)'] if '8:1:1 Test F1 (%)' in row else row.get('8:1:1 F1 (%)', 0.0)\n"
                "    f1_vals = [f1_111, f1_631, f1_811]"
            )
            if target in cell.source:
                cell.source = cell.source.replace(target, replacement)
                print(f"Patched {path} cell {idx}")
                modified = True
    if modified:
        with open(path, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
print("Done patching summary notebooks.")
