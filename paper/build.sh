#!/usr/bin/env bash
# Build paper/main.pdf (and the committed copy, paper/slipstream.pdf) with pdfLaTeX, as Overleaf does. Twice, so cross-references settle.
#
#   paper/build.sh
#
# Needs pdflatex with classicthesis, KOMA-Script and the Palatino fonts (TeX Live has all of them). XeTeX-based
# tools such as tectonic switch classicthesis to OpenType fonts looked up by system name, which is not this look.
set -euo pipefail
cd "$(dirname "$0")"
PATH=$HOME/.local/texlive/bin/universal-darwin:$PATH
for _ in 1 2; do
  pdflatex -interaction=nonstopmode -halt-on-error main.tex > main.build.log || { tail -n 30 main.build.log; exit 1; }
done
grep -E "LaTeX Warning: (Reference|Citation)|Overfull" main.log || true
cp main.pdf slipstream.pdf      # the copy that is committed, so the write-up can be read on GitHub
echo "wrote paper/main.pdf ($(pdfinfo main.pdf | awk '/^Pages/ {print $2}') pages)"
