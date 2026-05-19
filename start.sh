#!/bin/bash
# Vevo 2 WebUI launcher script
# Usage: ./start.sh

set -e

# Activate venv if exists
test -d .venv && source .venv/bin/activate

# Set sensible defaults
HOST="127.0.0.1"
PORT="7860"
PYTHON=python3

# Export PYTHONPATH for local imports
export PYTHONPATH="$PYTHONPATH:$(pwd)"

# Try up to 10 ports if the default is busy
TRIES=10
for ((i=0; i<$TRIES; i++)); do
	CUR_PORT=$((PORT + i))
	echo "Trying to launch on $HOST:$CUR_PORT..."
	$PYTHON app.py --host $HOST --port $CUR_PORT && exit 0
	echo "Port $CUR_PORT failed, trying next..."
done
echo "All $TRIES ports ($PORT-$((PORT+TRIES-1))) failed. Exiting."
exit 1
