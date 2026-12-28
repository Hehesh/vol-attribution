"""Figures and tables built from saved results (nothing is recomputed).

Every builder writes to outputs/figures/<script name>/ and outputs/tables/<script name>/, so a file's folder says
which script made it. Run after the experiments (or on the amended results stored in outputs/amend/).

    make_readme_figures   the three figures shown in README.md
    make_figures          figures of the analysis (--corrected for the amended results)
    make_tables           tables of the analysis (--corrected for the amended results)
    make_final_assets     numbers, tables and figures of the main write-up (--corrected)
    make_revised_assets   uncorrected and corrected results side by side
    make_summary_assets   tables for the summary of all tests
    make_draft_assets     tables and figures for the weekly and regime parts
    make_weekly_tables    full tables of the weekly extension (Markdown)
"""
from _runner import Pipeline

p = Pipeline("09_figures_and_tables", __doc__)

p.step("README figures", "make_readme_figures.py")
p.step("figures", "make_figures.py", "--corrected")
p.step("tables", "make_tables.py", "--corrected")
p.step("main write-up assets", "make_final_assets.py", "--corrected")
p.step("corrected against uncorrected", "make_revised_assets.py")
p.step("summary of all tests", "make_summary_assets.py")
p.step("weekly and regime assets", "make_draft_assets.py")
p.step("weekly tables", "make_weekly_tables.py")
