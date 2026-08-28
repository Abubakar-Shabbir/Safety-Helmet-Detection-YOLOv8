# How `final_report.pdf` gets (re)generated

This is automatic — the notebook's last cell ("Sync Documentation &
Repository Artifacts") does this for you after every training run:

1. `scripts/update_docs.py` reads the real files under
   `outputs/training_results/` (metrics JSON, `args.yaml`, `results.csv`,
   dataset counts, `git remote`) and rewrites `report/final_report.md`'s
   author/date/GPU/repo-URL fields and its "REPORT STATUS" metrics
   snapshot in place — it never touches the hand-written analysis
   sections (dataset rationale, error analysis, improvements), only the
   numeric/identity fields that a real run actually produces.
2. It then calls `scripts/render_report_pdf.py` to regenerate
   `report/final_report.pdf` from the updated Markdown, provided `fpdf2`
   is installed (the notebook cell installs it with `pip install fpdf2`
   first).

## Running it outside the notebook

```bash
python -m venv .venv-report        # optional, keeps fpdf2 out of your main env
.venv-report/bin/pip install fpdf2
.venv-report/bin/python scripts/update_docs.py
```

`update_docs.py` calls the PDF renderer itself once it detects `fpdf2` is
importable, so there's no separate render step to remember.

## What's still hand-written

`report/final_report.md`'s narrative sections (problem definition, dataset
rationale, per-image error analysis discussion, "what I learned") are
prose, not numbers pulled from a file, so they aren't regenerated
automatically. If you retrain and get meaningfully different results,
re-read those sections and update anything that no longer matches — the
auto-synced "REPORT STATUS" box at the top always shows the real, current
numbers so you can spot that at a glance.

Only one row in `CHECKLIST.md` requires a genuine manual step end to end:
the ≥100 manually-annotated/reviewed images requirement (`README.md` §6).
