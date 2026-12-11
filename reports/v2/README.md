# Final report v2

Open `report.pdf` for the seven-page, two-column IEEE conference report.
`report.tex` is the editable LaTeX source. `final_report_v2_1.pdf` is the supplied
reference and is preserved unchanged; `reference_extracted.txt` contains its text.

The report follows the supplied contributor sections and includes the spectral
bin-count, autoencoder, reference-pipeline, and phase-randomization experiments.
It credits Aman, Meirzhan, Darkhan, Danial, Alen, and Yeradil, and names Darkhan,
Danial, and Aman for reporting improvements. The GitHub and supplied Drive links
are clickable in the PDF. Access permissions on those sharing links were not verified.

## Build

All compilation assets are local. No dataset, training dependencies, shell escape,
network access, or bibliography processor is required. With pdfLaTeX, Python 3,
and standard TeX packages installed, run:

```bash
bash build.sh
```

From the repository root in PowerShell with the existing WSL installation:

```powershell
wsl -d Ubuntu-24.04 -- bash /mnt/d/myfiles/NU/csci494/upload/cosmoreg/reports/v2/build.sh
```

The build performs three pdfLaTeX passes and runs `verify_build.py`. The check
rejects LaTeX errors/warnings, unresolved references, missing characters, overfull
boxes, missing figure files, and evidence hash mismatches. Normal IEEE column
justification can produce underfull-box notices; their count is recorded without
failing the build. `build_verification.json` records the final PDF hash and pages.

The bundled, unmodified `IEEEtran.cls` is IEEEtran V1.8b, obtained from
<https://mirrors.ctan.org/macros/latex/contrib/IEEEtran/IEEEtran.cls>.
Its license and authorship are retained in the file.

## Evidence and regeneration

`figures/` contains 14 included figures. `evidence/` holds selected saved results,
scientific implementation sources, and the phase predictions needed for direct
metric checks. `source_manifest.json` records original repository paths, local
paths, and SHA-256 hashes. The historical common-test and new reference/phase
scores are distinct saved evaluations, explicitly identified in the report.

Run `python reports/v2/prepare_report.py` from the full repository to refresh
the local evidence, copied figures, explanatory schematic, comparison plots, and
autoencoder table. This requires NumPy and matplotlib, and does not train or run
models. Rebuild afterward. Regeneration intentionally refreshes generated files
under this v2 folder; it leaves v1 and original experiment artifacts untouched.

`python reports/v2/verify_evidence.py` recomputes all 32 phase MAE/RMSE values
from saved predictions, checks 1,800 maps / 120 simulations, and writes
`evidence_verification.json`. It requires NumPy. No new predictions are generated.

`python reports/v2/inspect_pdf.py` checks page bounds and empty pages, extracts
external links, and renders previews under `build/preview/`. This optional step
requires PyMuPDF and Pillow. Local PDF-reader dependencies downloaded during
preparation are isolated in the ignored `.tools/` folder. `pdf_inspection.json`
records the result. Page previews were also visually inspected.

No model retraining or new test-set model selection was performed for this report.
