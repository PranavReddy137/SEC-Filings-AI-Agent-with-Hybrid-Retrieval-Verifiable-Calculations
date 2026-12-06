#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
    echo "Usage: sh scripts/cpai-pages.sh <new-output-directory>" >&2
    exit 2
fi

output=$1
mkdir -- "$output"
mkdir -- "$output/archive"

for file in architecture.js catalog.js data.js engineering.html index.html presentation.js workspace.css workspace.js; do
    cp "site/research/$file" "$output/$file"
done

cp site/.nojekyll "$output/.nojekyll"
for file in cpai-replays.json cpai.css cpai.js index.html; do
    cp "site/$file" "$output/archive/$file"
done
