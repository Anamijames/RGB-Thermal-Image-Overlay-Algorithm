# RGB - Thermal Alignment

This project aligns thermal images (suffix `_T.JPG`) to their corresponding RGB images (suffix `_Z.JPG`) and writes the aligned thermal images with suffix `_AT.JPG`.

# RGB ↔ Thermal alignment (simple)

This small utility aligns thermal images (files named `XXXX_T.JPG`) to their corresponding RGB images (`XXXX_Z.JPG`). For each matching pair the script writes:

- `XXXX_AT.JPG` — the thermal image warped into the RGB coordinate frame (RGB is not modified)
- `XXXX_Z.JPG` — a copy of the original RGB file (placed in the output folder for submission convenience)
- `alignment_report.csv` — per-pair report with chosen method and a numeric score

Quick start (PowerShell)

1) Create a Python environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2) Run the automatic alignment (safe defaults — no overlay):

```powershell
python align_thermal_to_rgb.py --input-dir "input-images" --output-dir "aligned-output"
```

3) If you want visual overlays for debugging (thermal colormap blended over RGB):

```powershell
python align_thermal_to_rgb.py --input-dir "input-images" --output-dir "aligned-output" --write-overlay
```

4) Force feature-based matching (ORB/AKAZE) for all pairs:

```powershell
python align_thermal_to_rgb.py --input-dir "input-images" --output-dir "aligned-output" --force-feature --write-overlay
```

When automatic methods fail

- Cross-spectral pairs (thermal vs visible) sometimes cannot be registered automatically. In that case the script falls back to saving a resized thermal image to avoid producing broken, highly distorted outputs.
- For guaranteed perfect alignment, supply manual correspondences via a CSV (`--control-file manual_points.csv`) with rows:
	`identifier,x_rgb,y_rgb,x_thermal,y_thermal`

Interactive control-point helper

You can collect points with the included small GUI helper. Example (collect points for a single pair and append to `manual_points.csv`):

```powershell
python -c "from align_thermal_to_rgb import interactive_collect_points; interactive_collect_points('input-images\\DJI_20250530121724_0004_Z.JPG','input-images\\DJI_20250530121724_0004_T.JPG','manual_points.csv')"
```

After collecting points run:

```powershell
python align_thermal_to_rgb.py --input-dir "input-images" --output-dir "aligned-output" --control-file manual_points.csv
```

Diagnostics

- `aligned-output/alignment_report.csv` — CSV with identifier, chosen method and score for each pair.
- `aligned-output/diagnostics/` — (when available) visualizations of feature matches and side-by-side RGB | aligned thermal images.

Notes

- The script is intentionally conservative: it avoids applying extreme homographies that produce visible artifacts. When that happens it falls back to a safe resized thermal image and records the result in the CSV.
- If you want advanced automatic registration (SIFT/learned cross-domain descriptors), I can add that — it requires extra dependencies (opencv-contrib or model weights).

If you want, I can now:
- Walk you through collecting manual points for one example pair and produce a perfect aligned output, or
- Add a simple bulk GUI to step through all pairs and save points interactively.
