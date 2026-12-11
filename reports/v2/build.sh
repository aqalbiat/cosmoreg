#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p build
for pass in 1 2 3; do
    pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error \
        -file-line-error report.tex > "build/pass-${pass}.stdout.txt" 2>&1 || {
        tail -n 50 "build/pass-${pass}.stdout.txt"
        exit 1
    }
done
python3 verify_build.py
