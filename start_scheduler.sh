#!/bin/bash
# Start the PMU bot scheduler if not already running.
# Same pattern as bot_trading_US.

cd /config/bot_PMU/pmu-bot

if pgrep -f "src.scheduler" > /dev/null; then
    echo "PMU Scheduler already running"
else
    nohup /lsiopy/bin/python -m src.scheduler > /dev/null 2>&1 &
    echo "PMU Scheduler started (PID: $!)"
fi
