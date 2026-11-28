#!/bin/bash

echo "🔍 Verifying Name Anagram Generator Web Installation..."
echo ""

# Colors
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

errors=0

# Check Python
echo "Checking Python..."
if python3 --version &>/dev/null; then
    echo -e "${GREEN}✓${NC} Python installed: $(python3 --version)"
else
    echo -e "${RED}✗${NC} Python not found"
    errors=$((errors + 1))
fi

# Check virtual environment
echo ""
echo "Checking virtual environment..."
if [ -d "venv" ]; then
    echo -e "${GREEN}✓${NC} Virtual environment exists"
else
    echo -e "${RED}✗${NC} Virtual environment not found"
    errors=$((errors + 1))
fi

# Check required files
echo ""
echo "Checking required files..."
files=(
    "app.py"
    "templates/index.html"
    "static/css/style.css"
    "static/js/app.js"
    "GETTING_STARTED.md"
    "README-WEB.md"
    "DEPLOYMENT.md"
)

for file in "${files[@]}"; do
    if [ -f "$file" ]; then
        echo -e "${GREEN}✓${NC} $file"
    else
        echo -e "${RED}✗${NC} $file (MISSING)"
        errors=$((errors + 1))
    fi
done

# Check Flask (if venv activated)
echo ""
echo "Checking Flask installation..."
if source venv/bin/activate 2>/dev/null && python -c "import flask" 2>/dev/null; then
    echo -e "${GREEN}✓${NC} Flask is installed"
else
    echo -e "${YELLOW}⚠${NC} Flask not installed (will install on first run)"
fi

# Check other dependencies
echo ""
echo "Checking other dependencies..."
source venv/bin/activate 2>/dev/null
if python -c "from transformers import AutoModelForSeq2SeqLM; from anagram.generator import generate_top_anagrams" 2>/dev/null; then
    echo -e "${GREEN}✓${NC} Anagram module dependencies available"
else
    echo -e "${YELLOW}⚠${NC} Some anagram dependencies may be missing"
fi

# Summary
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if [ $errors -eq 0 ]; then
    echo -e "${GREEN}✓ Installation verified successfully!${NC}"
    echo ""
    echo "Next steps:"
    echo "  1. source venv/bin/activate"
    echo "  2. pip install flask flask-cors"
    echo "  3. python app.py"
    echo "  4. Open http://localhost:5000"
else
    echo -e "${RED}✗ Found $errors issue(s)${NC}"
    echo ""
    echo "Please fix the issues above and try again."
fi

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
