#!/bin/bash

# Create Logs directory if it doesn't exist
mkdir -p Logs

# Get timestamp
TS=$(date +"%Y-%m-%d-%H-%M-%S")

# Log file (inside Logs/)
LOG="Logs/log_graph_loader_full_save_${TS}.txt"

# PID file (fixed name, appending)
PIDFILE="process_id.txt"

# Run script in background, redirect output, and save PID
nohup python3 00_sim_SI_undirected_graph_loader_full_save.py > "$LOG" 2>&1 &

# Append PID and timestamp to file
echo "$! $TS" >> "$PIDFILE"

echo "Script started with PID $!. Logs -> $LOG"