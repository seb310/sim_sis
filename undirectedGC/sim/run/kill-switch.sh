#!/usr/bin/env bash

PID="$1"

if [[ -z "$PID" ]]; then
    echo "Usage: $0 <PID>"
    exit 1
fi

if ! kill -0 "$PID" 2>/dev/null; then
    echo "No such process: $PID"
    exit 1
fi

pids=$(pstree -p "$PID" | grep -o '([0-9]\+)' | tr -d '()' | tac)

echo "Killing process tree:"
echo "$pids"

kill -TERM $pids 2>/dev/null
sleep 2
kill -KILL $pids 2>/dev/null