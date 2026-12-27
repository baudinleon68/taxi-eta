#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "Error: Exactly two arguments required." >&2
    echo "Usage: $0 <YYYY> <MM>" >&2
    exit 1
fi

YEAR="$1"
MONTH="$2"

if ! [[ "$YEAR" =~ ^[0-9]{4}$ ]] || ! [[ "$MONTH" =~ ^(0[1-9]|1[0-2])$ ]]; then
    echo "Error: Invalid year ($YEAR) or month ($MONTH). Expected YYYY and MM (01-12)." >&2
    exit 1
fi

DATA_DIR="data/raw"
mkdir -p "$DATA_DIR"

FILE_NAME="yellow_tripdata_${YEAR}-${MONTH}.parquet"
DEST_PATH="${DATA_DIR}/${FILE_NAME}"
HOST="d37ci6vzurychx.cloudfront.net"
URL="https://${HOST}/trip-data/${FILE_NAME}"

if [ -f "$DEST_PATH" ]; then
    echo "Skipping: $DEST_PATH already exists."
    exit 0
fi

echo "Downloading $FILE_NAME..."
if ! curl -fSL "$URL" -o "${DEST_PATH}.tmp"; then
    rm -f "${DEST_PATH}.tmp"
    echo "Error: Failed to download $URL" >&2
    exit 1
fi

mv "${DEST_PATH}.tmp" "$DEST_PATH"
echo "Successfully saved to $DEST_PATH"
