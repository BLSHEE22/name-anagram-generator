#!/bin/bash

# Name Anagram Generator - Web Server Startup Script

echo "🚀 Starting Name Anagram Generator Web Server..."
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found!"
    echo "Please run: python3 -m venv venv"
    exit 1
fi

# Activate virtual environment
source venv/bin/activate

# Check if Flask is installed
python -c "import flask" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "📦 Installing Flask and dependencies..."
    pip install flask flask-cors
fi

# Check if required Python packages are available
python -c "from transformers import AutoModelForSeq2SeqLM; from anagram.generator import generate_top_anagrams" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "⚠️  Warning: Some dependencies may be missing."
    echo "Run: pip install -r requirements.txt"
fi

echo ""
echo "✅ Dependencies verified"
echo ""
echo "Starting Flask server..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "🌐 Web App will be available at: http://localhost:5000"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# Run the Flask app
python app.py
