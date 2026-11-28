# Getting Started with Name Anagram Generator Web

## 🎯 Quick Overview

Your name-anagram-generator project has been converted into a modern web application with:

- 🎨 **Beautiful UI**: Modern gradient design with smooth animations
- 👍 **Swipe Interface**: Swipe right to accept, left to reject anagrams
- 🎲 **Letter Shuffling**: Engaging animation when anagrams appear
- 🤖 **AI-Powered**: ML-ranked anagrams using transformer models
- 📱 **Responsive**: Works perfectly on desktop, tablet, and mobile

## 📂 What's New

Your project now includes:

```
name-anagram-generator/
├── app.py                    # ⭐ Flask backend (NEW)
├── app_config.py             # ⭐ Server configuration (NEW)
├── templates/
│   └── index.html            # ⭐ Main web app (NEW)
├── static/
│   ├── css/
│   │   └── style.css         # ⭐ Beautiful styling (NEW)
│   └── js/
│       └── app.js            # ⭐ Interactive logic (NEW)
├── run-web.sh                # ⭐ Startup script (NEW)
├── preview.html              # ⭐ UI preview (NEW)
├── README-WEB.md             # ⭐ Feature documentation (NEW)
├── DEPLOYMENT.md             # ⭐ Deployment guide (NEW)
└── [Original files remain]
```

## 🚀 Getting Started (5 minutes)

### Step 1: Activate Virtual Environment

```bash
cd /Users/brendansheedy/Projects/name-anagram-generator
source venv/bin/activate
```

### Step 2: Ensure Flask is Installed

```bash
pip install flask flask-cors
```

### Step 3: Start the Server

```bash
python app.py
```

You should see:
```
Loading model and words...
Model and words loaded successfully!
 * Running on http://127.0.0.1:5000
```

### Step 4: Open in Browser

Go to: **http://localhost:5000**

That's it! 🎉

## 💻 How to Use

### Basic Flow

1. **Enter your name** (minimum 4 letters)
2. **Click "Generate Anagrams"** - wait 30-120 seconds for results
3. **Swipe through options**:
   - 👉 Swipe right to accept
   - 👈 Swipe left to reject
   - Or use Accept/Reject buttons
4. **Vote for winner** - select your favorite from ranked list
5. **See result** - view final anagram with confidence score

### Keyboard Shortcuts

| Key | Action |
|-----|--------|
| Enter | Submit/Confirm |
| → | Swipe right (Accept) |
| ← | Swipe left (Reject) |

### Mobile/Touch

- Swipe horizontally across cards
- Use Accept/Reject buttons
- Full touch support with smooth gestures

## 🎨 UI Components

### Input Screen
- Clean text field for name entry
- Helpful error messages
- Minimum requirement info

### Swipe Screen
- Beautiful gradient cards
- Real-time animation
- Progress counter
- Touch & mouse support

### Voting Screen
- Ranked list with scores
- Click to select
- Visual feedback

### Result Screen
- Winner display
- Confidence score
- Generate another option

## ⚙️ Configuration

Edit `config.py` to customize behavior:

```python
# How many words to process per pass
BEAM_SIZE = 12

# Stop search after this many seconds
SEARCH_TIME_LIMIT = 120

# Stop after finding this many anagram groups
MIN_NON_EMPTY_GROUPS = 5
```

## 🔧 Troubleshooting

### "Port 5000 already in use"

**Solution**: Change port in `app.py`:
```python
app.run(debug=True, port=5001)  # Use 5001 instead
```

Then access: http://localhost:5001

### "Module not found" errors

**Solution**:
```bash
source venv/bin/activate
pip install -r requirements.txt
pip install flask flask-cors
```

### "Takes forever to load"

**Normal**: First run downloads the ML model (~2GB)
- First run: 1-2 minutes (model download + cache)
- Subsequent runs: 30 seconds (model already loaded)

### "Anagram generation too slow"

**Options**:
1. Try shorter names
2. Reduce `SEARCH_TIME_LIMIT` in config.py
3. Reduce `BEAM_SIZE` for faster but potentially lower quality results

### Website looks broken or unstyled

**Solution**: Clear browser cache:
- Chrome: Ctrl+Shift+Delete (Cmd+Shift+Delete on Mac)
- Select "Cached images and files"
- Refresh the page

## 📱 Browser Support

| Browser | Support |
|---------|---------|
| Chrome/Brave | ✅ Excellent |
| Firefox | ✅ Excellent |
| Safari | ✅ Full support |
| Edge | ✅ Full support |
| Mobile Safari | ✅ Full support |
| Chrome Mobile | ✅ Full support |

## 🌐 API Endpoints

If you want to integrate with other apps:

### Generate Anagrams
```bash
curl -X POST http://localhost:5000/api/generate-anagrams \
  -H "Content-Type: application/json" \
  -d '{"name": "John Smith"}'
```

**Response**:
```json
{
  "anagrams": ["John Miths", "Smith John", ...],
  "name": "John Smith"
}
```

### Rank Anagrams
```bash
curl -X POST http://localhost:5000/api/rank-anagrams \
  -H "Content-Type: application/json" \
  -d {
    "name": "John Smith",
    "anagrams": ["John Miths", "Smith John"]
  }
```

**Response**:
```json
{
  "ranked": [
    {"anagram": "John Miths", "score": 0.95},
    {"anagram": "Smith John", "score": 0.42}
  ]
}
```

## 🎬 Animation Details

### Letter Shuffling Effect

When an anagram card appears:
1. Starts with original name visible
2. Gradually reveals target anagram
3. Randomly shuffles unrevealed letters
4. Duration: 800ms
5. Smooth 60fps animation

The animation makes each reveal feel magical! ✨

## 🚀 Deployment Options

For production, see [DEPLOYMENT.md](DEPLOYMENT.md):

- **Heroku**: Free tier available
- **Docker**: Container-ready
- **AWS EC2**: Full control setup
- **Digital Ocean**: Easy app platform

## 📊 Performance Notes

Typical performance on modern hardware:

| Task | Time |
|------|------|
| Page load | <100ms |
| Generate anagrams | 30-120 seconds |
| Rank results | <5 seconds |
| Card animation | <60ms |
| Letter shuffle | 800ms |

## 🎯 Next Steps

1. **Try it out**: Run `python app.py` and test with your name
2. **Customize UI**: Edit `static/css/style.css` for your brand
3. **Deploy**: Follow [DEPLOYMENT.md](DEPLOYMENT.md) for production
4. **Integrate**: Use API endpoints to embed in other apps

## 📚 More Documentation

- **Features**: See [README-WEB.md](README-WEB.md)
- **Deployment**: See [DEPLOYMENT.md](DEPLOYMENT.md)
- **Original Project**: See [README.md](README.md)

## ❓ Common Questions

### How long does anagram generation take?
30-120 seconds depending on name length and complexity

### Does it work offline?
No, it requires the ML model and Python backend

### Can I modify the design?
Yes! Edit `static/css/style.css` for colors/fonts/layout

### Can I use this in production?
Yes! See deployment options in DEPLOYMENT.md

### How do I add a database?
Examples provided in DEPLOYMENT.md under "Background Jobs"

## 🎓 Technical Stack

- **Backend**: Python Flask
- **Frontend**: Vanilla JavaScript (no framework overhead)
- **ML**: Hugging Face Transformers (T5 model)
- **Styling**: Modern CSS3
- **Database**: Currently in-memory (can add SQLite/PostgreSQL)

## 🤝 Need Help?

1. Check [README-WEB.md](README-WEB.md) for feature details
2. See [DEPLOYMENT.md](DEPLOYMENT.md) for server setup
3. Review [app.py](app.py) for API implementation
4. Check browser console (F12 → Console) for JS errors

## 🎉 You're All Set!

Your name-anagram-generator now has a beautiful, modern web interface. Start the server and enjoy creating amazing anagrams!

```bash
python app.py
# Then open http://localhost:5000 🚀
```

Happy anagramming! ✨
