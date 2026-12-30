#!/usr/bin/env bash
# Run from a checkout with Tectonic on PATH, or pass TECTONIC=/path/to/tectonic.
set -eu
cd "$(dirname "$0")/.."
mkdir -p output/pdf tmp/pdfs
build=$(mktemp -d "$PWD/tmp/pdfs/kwantgpu.XXXXXXXX")
mkdir -p "$build/src/figures" "$build/check"
cp paper/main.tex paper/references.bib paper/controls.tex paper/timings.tex "$build/src/"
cp paper/figures/*.pdf "$build/src/figures/"
engine=${TECTONIC:-tectonic}
args=(--keep-logs --keep-intermediates)
if [[ ${ONLY_CACHED:-0} == 1 ]]; then args+=(--only-cached); fi
"$engine" "${args[@]}" --outdir "$build" "$build/src/main.tex"
cp "$build/main.bbl" "$build/src/"
tar -czf output/kwantgpu-prb-source.tar.gz -C "$build/src" main.tex references.bib main.bbl timings.tex controls.tex figures
tar -xzf output/kwantgpu-prb-source.tar.gz -C "$build/check"
"$engine" "${args[@]}" --outdir "$build/check" "$build/check/main.tex"
if grep -E 'Overfull|undefined references|Citation .* undefined|Missing character' "$build/check/main.log"; then
    echo 'Check the layout and references before distribution.' >&2
    exit 1
fi
cp "$build/check/main.pdf" output/pdf/kwantgpu.pdf
pdfinfo output/pdf/kwantgpu.pdf | grep -E 'Pages:|Page size:'
