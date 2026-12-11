#!/usr/bin/env bash
# Build the A0 poster board. usage: bash build_a0.sh
# On Gilbreth: module load texlive/20220321
set -euo pipefail
cd "$(dirname "$0")"
command -v pdflatex >/dev/null || module load texlive/20220321
pdflatex -interaction=nonstopmode a0_poster.tex
pdflatex -interaction=nonstopmode a0_poster.tex
grep "Output written" a0_poster.log
