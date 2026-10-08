#!/usr/bin/env bash
# Build the MIG 2026 poster submission PDF.
#   usage: bash build.sh
# Requires a TeX distribution with acmart. On Gilbreth: module load texlive/20220321
set -euo pipefail
cd "$(dirname "$0")"
command -v pdflatex >/dev/null || module load texlive/20220321
pdflatex -interaction=nonstopmode mig2026_poster.tex
bibtex   mig2026_poster
pdflatex -interaction=nonstopmode mig2026_poster.tex
pdflatex -interaction=nonstopmode mig2026_poster.tex
grep "Output written" mig2026_poster.log
