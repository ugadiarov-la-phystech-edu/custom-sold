#!/usr/bin/env bash
# Build the schemas: each fig*.tex to a PDF and a PNG (200 dpi) next to it. Usage: ./build.sh [fig1_overview ...]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
figures=("$@")
[[ ${#figures[@]} -gt 0 ]] || figures=($(ls fig*.tex | sed 's/\.tex$//'))
for figure in "${figures[@]}"; do
    pdflatex -interaction=nonstopmode -halt-on-error "$figure.tex" > "$figure.build.log" 2>&1 \
        || { grep -A5 '^!' "$figure.build.log" >&2; echo "FAILED: $figure (see $figure.build.log)" >&2; exit 1; }
    pdftoppm -png -r 200 -singlefile "$figure.pdf" "$figure"
    rm -f "$figure.aux" "$figure.log" "$figure.build.log"
    echo "built $figure.pdf, $figure.png"
done
