#!/bin/bash
# Quick Start Script for Emotion Agent

echo "Starting Emotion Agent Setup..."
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed. Please install Python 3.8+ first."
    exit 1
fi

# Check if Node.js is installed
if ! command -v node &> /dev/null; then
    echo "ERROR: Node.js is not installed. Please install Node.js first."
    exit 1
fi

echo "SUCCESS: Python and Node.js found"
echo ""

# Backend setup
echo "Setting up Backend..."
cd backend
pip install -r requirements.txt
echo "SUCCESS: Backend dependencies installed"
echo ""

# Train model
echo "Training Emotion Detection Model..."
echo "This may take 15-20 minutes depending on your hardware..."
python -m src.train
echo "SUCCESS: Model trained and saved!"
echo ""

# Frontend setup
echo "Setting up Frontend..."
cd ../frontend
npm install
echo "SUCCESS: Frontend dependencies installed"
echo ""

echo "Setup complete!"
echo ""
echo "Next steps:"
echo "1. Open two terminal windows"
echo "2. In terminal 1: cd backend && python main.py"
echo "3. In terminal 2: cd frontend && npm run dev"
echo "4. Open http://localhost:5173 in your browser"
