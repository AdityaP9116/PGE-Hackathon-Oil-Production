import json
import os
import zipfile
import shutil
import re

# Config
NOTEBOOKS = {
    "V8_Deep_Ensemble": "superjarvis/Longhorns_accuracy_maximizer_v8_stacked_weighted.ipynb",
    "Slides_Baseline": "superjarvis/jarvis_slides_winning_FIXED_spatial_lgbm_stack_sandconv.ipynb"
}
BUNDLE_DIR = "benchmark_bundle_v3"
ZIP_NAME = "superjarvis_benchmark_v3.zip"

def nb_to_py(nb_path, output_name):
    """Convert notebook to python script with robust syntax handling."""
    try:
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
    except Exception as e:
        print(f"Skipping {nb_path}: {e}")
        return False
        
    code_cells = []
    
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            source_lines = cell["source"]
            clean_lines = []
            for line in source_lines:
                # Preserve original line ending behavior
                sline = line.rstrip('\n\r')
                stripped = sline.lstrip()
                
                # Calculate leading whitespace
                leading_ws = sline[:len(sline) - len(stripped)]
                
                # Handle magics - PRESERVE INDENTATION
                if stripped.startswith("!") or stripped.startswith("%"):
                    # Use 'pass' with original indentation
                    clean_lines.append(f"{leading_ws}pass  # {stripped}")
                else:
                    clean_lines.append(sline)
            
            code_cells.append("\n".join(clean_lines))
            
    full_code = "\n\n# --- CELL ---\n\n".join(code_cells)
    
    # Save
    with open(os.path.join(BUNDLE_DIR, output_name), "w", encoding="utf-8") as f:
        f.write(full_code)
    return True

# 1. Prep Dir
if os.path.exists(BUNDLE_DIR):
    shutil.rmtree(BUNDLE_DIR)
os.makedirs(BUNDLE_DIR)

# 2. Convert Scripts
valid_scripts = []
for name, path in NOTEBOOKS.items():
    print(f"Converting {name}...")
    py_name = f"run_{name}.py"
    if nb_to_py(path, py_name):
        valid_scripts.append(py_name)

# 3. Create Master Runner
runner_code = """
import subprocess
import sys
import time
import os

SCRIPTS = {scripts}

print("="*60)
print("SUPERJARVIS BENCHMARK RUNNER V3")
print("="*60)

# Debug: Check files
print("[Debug] Current Directory Files:")
for f in os.listdir("."):
    print(f"  - {f}")

# Check for required files
required = ["Well_log_data_production_wells.csv", "2d_sand_proportion.npy"]
missing = [r for r in required if not os.path.exists(r)]
if missing:
    print("\\n[ERROR] Missing required data files:")
    for m in missing:
        print(f"  - {m}")
    print("\\nPlease upload the CSV and NPY files to Colab before running.")
    sys.exit(1)

def install_deps():
    print("\\n[Setup] Installing dependencies...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "scikit-learn", "pandas", "numpy", "matplotlib", "xgboost", "lightgbm", "catboost", "PyWavelets", "torch", "scipy"])

install_deps()

for script in SCRIPTS:
    print(f"\\n\\n{'='*40}")
    print(f"RUNNING: {script}")
    print(f"{'='*40}")
    start = time.time()
    try:
        subprocess.run([sys.executable, script], check=True)
        dur = time.time() - start
        print(f"\\n[OK] {script} finished in {dur:.2f}s")
    except subprocess.CalledProcessError:
        print(f"\\n[FAIL] {script} FAILED")

print("\\n\\n" + "="*60)
print("BENCHMARK COMPLETE")
print("="*60)
""".replace("{scripts}", str(valid_scripts))

with open(os.path.join(BUNDLE_DIR, "run_all.py"), "w", encoding="utf-8") as f:
    f.write(runner_code)

# 4. Zip It
print(f"Zipping to {ZIP_NAME}...")
with zipfile.ZipFile(ZIP_NAME, "w") as zf:
    for root, _, files in os.walk(BUNDLE_DIR):
        for file in files:
            abs_path = os.path.join(root, file)
            arc_name = file # flatten
            zf.write(abs_path, arc_name)

print("Done.")
