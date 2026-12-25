#!/bin/sh
# Collect the sources of the paper in one flat archive, as arXiv wants them, and check that it compiles alone.
# Run from paper/ once no bracket is left to complete: ./arxiv.sh arxiv.tar.gz
set -eu
if grep -n '\[To be completed\|\[affiliation' paper.tex; then
    echo "complete these places first" >&2
    [ "${2:-}" = --anyway ] || exit 1
fi
d=$(mktemp -d)
cp ./*.tex "$d"
for f in $(sed -n 's/.*includegraphics\[[^]]*\]{\(.*\)}.*/\1/p' paper.tex); do cp "$f" "$d"; done
sed -i 's/\(includegraphics\[[^]]*\]{\).*\/\([^/}]*}\)/\1\2/' "$d/paper.tex"
tar -C "$d" -czf "$1" .
(cd "$d" && latexmk -pdf -interaction=nonstopmode paper.tex > log.txt 2>&1) || { tail -30 "$d/log.txt" >&2; exit 1; }
echo "$1 compiles: $(pdfinfo "$d/paper.pdf" | sed -n 's/Pages: *//p') pages"
