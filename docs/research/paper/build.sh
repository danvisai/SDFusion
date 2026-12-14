#!/bin/bash
# pdflatex -> bibtex -> pdflatex x2. On Gilbreth: module load texlive/20220321
set -e
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error gentowns.tex >/dev/null
bibtex gentowns >/dev/null || true
pdflatex -interaction=nonstopmode -halt-on-error gentowns.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error gentowns.tex >/dev/null
grep "Output written" gentowns.log
