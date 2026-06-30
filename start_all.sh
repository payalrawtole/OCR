#!/bin/bash

# Script to start both backend and frontend servers

echo "Starting PaddleOCR-VL backend server..."
cd /Users/macbook/PaddleOCR
./run_backend.sh &

# Give the backend a moment to start
sleep 5

echo "Starting React frontend..."
cd /Users/macbook/PaddleOCR/frontend
./run_frontend.sh

echo "Both servers are running!"
