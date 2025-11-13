#!/bin/bash

# Multi-Agent Research Assistant - Run Script

echo "🚀 Starting Multi-Agent Research Assistant..."
echo ""

# Check if .env exists
if [ ! -f .env ]; then
    echo "⚠️  Warning: .env file not found!"
    echo "Please copy .env.example to .env and add your API keys."
    echo ""
    echo "Run: cp .env.example .env"
    echo "Then edit .env with your OpenAI and Serper API keys."
    exit 1
fi

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "📥 Installing dependencies..."
pip install -q -r requirements.txt

# Run the application
echo ""
echo "✨ Launching application..."
echo "🌐 Open your browser at http://localhost:8501"
echo ""

streamlit run app.py
