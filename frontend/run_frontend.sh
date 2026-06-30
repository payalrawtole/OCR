#!/bin/bash

cd "$(dirname "$0")"

if [ ! -d "node_modules" ]; then
    echo "Installing frontend dependencies..."
    npm install
fi

echo "Starting React frontend on http://127.0.0.1:5173..."
npm run dev
