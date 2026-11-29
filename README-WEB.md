# Name Anagram Generator - Web Version

A modern web application that generates creative anagrams of names using machine learning. Users can swipe through anagrams, vote for their favorites, and find the perfect anagram match!

## Features

✨ **Modern React-inspired UI** with smooth animations and card-based design
👍 **Swipe Interface** - Swipe right to accept, swipe left to reject anagrams
🎲 **Shuffling Animation** - Anagrams are displayed with an engaging letter-shuffling animation
🤖 **ML-Powered Ranking** - Uses transformer models to rank anagrams by quality
📊 **Interactive Voting** - Vote for your favorite anagram with a visual ranking system
📱 **Responsive Design** - Works seamlessly on desktop, tablet, and mobile devices

## Architecture

- **Backend**: Python Flask API
- **Frontend**: Vanilla JavaScript (modern, no framework bloat)
- **ML Engine**: Hugging Face Transformers (T5 model)
- **Styling**: Modern CSS3 with gradients and animations

## Project Structure

```
name-anagram-generator/
├── app.py                    # Flask backend server
├── templates/
│   └── index.html            # HTML template
├── static/
│   ├── css/
│   │   └── style.css         # Styling
│   └── js/
│       └── app.js            # Main application logic
├── anagram/                  # Original anagram generation module
│   ├── generator.py
│   └── anagram_solver.py
├── config.py                 # Configuration settings
├── requirements-web.txt      # Python dependencies
└── README.md                 # This file
```

## Setup Instructions

### Prerequisites

- Python 3.8+
- Virtual environment (venv)
- Original project dependencies installed

### Installation

1. **Create and activate virtual environment** (if not already done):
   ```bash
   cd /Users/brendansheedy/Projects/name-anagram-generator
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   pip install flask flask-cors
   ```

3. **Run the application**:
   ```bash
   python app.py
   ```

4. **Access the web app**:
   Open your browser and navigate to `http://localhost:5000`

## Usage

1. **Enter Your Name**: Type your name in the input field (minimum 4 letters)
2. **Swipe Through Anagrams**: 
   - Swipe right or click "Accept" to like an anagram
   - Swipe left or click "Reject" to skip it
   - Desktop users can also use arrow keys
3. **Vote for Winner**: Select your favorite anagram from the ranked list
4. **View Result**: See your winning anagram with a confidence score
5. **Generate Again**: Click "Generate Another" to find anagrams for a different name

## API Endpoints

### POST `/api/generate-anagrams`
Generates anagrams for a given name.

**Request**:
```json
{
  "name": "John Smith"
}
```

**Response**:
```json
{
  "anagrams": ["John Smith", "John Miths", ...],
  "name": "John Smith"
}
```

### POST `/api/rank-anagrams`
Ranks selected anagrams by quality score.

**Request**:
```json
{
  "name": "John Smith",
  "anagrams": ["John Smith", "John Miths"]
}
```

**Response**:
```json
{
  "ranked": [
    {"anagram": "John Smith", "score": 0.95},
    {"anagram": "John Miths", "score": 0.42}
  ]
}
```

## Configuration

Edit `config.py` to customize:

- `BEAM_SIZE`: Number of words placed on stack per pass (default: 12)
- `SEARCH_TIME_LIMIT`: Duration to search for anagrams in seconds (default: 120)
- `MIN_NON_EMPTY_GROUPS`: Stop after finding this many anagram groups (default: 5)
- `SEARCH_TIME_LIMIT`: Time limit for anagram search (default: 120 seconds)

## UI Features

### Input Screen
- Clean text input for name entry
- Real-time error messages
- Helper text for minimum requirements

### Swipe Screen
- Beautiful gradient cards with anagrams
- Touch/mouse swipe support
- Keyboard shortcuts (arrow keys)
- Progress bar showing completion
- Counter showing current position
- Shuffling animation on each anagram

### Selection Rounds
- Keep your favorites in each round and select **Next** to move on. An animation highlights kept anagrams and strikes out unkept ones before the next round; it is skipped when reduced motion is enabled.
- The round indicator shows the current round and total rounds. In the final round, select **Continue to Voting**.

### Voting Screen
- Ranked list of accepted anagrams
- Visual score display for each option
- Click-to-select voting mechanism
- Confirm button to finalize choice

### Result Screen
- Large display of winning anagram
- Confidence score
- Original name reference
- Option to generate more anagrams

## Animation Details

The shuffling animation works by:
1. Starting with the original name displayed
2. Gradually revealing the target anagram letter-by-letter
3. Randomly shuffling unrevealed positions for visual effect
4. Using requestAnimationFrame for smooth 60fps animation
5. Duration: 800ms with customizable easing

## Browser Compatibility

- Chrome/Brave: ✅ Full support
- Firefox: ✅ Full support
- Safari: ✅ Full support
- Edge: ✅ Full support
- Mobile browsers: ✅ Full support with touch gestures

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| Enter | Submit name or confirm selection |
| → | Accept anagram (swipe right) |
| ← | Reject anagram (swipe left) |

## Performance Notes

- First load: ~30-60 seconds (loads ML model)
- Anagram generation: 30-120 seconds depending on name length
- Ranking: <5 seconds for typical number of selected anagrams
- Animation: Smooth 60fps on all modern devices

## Troubleshooting

### "Flask not found" error
```bash
source venv/bin/activate
pip install flask flask-cors
```

### Model loading takes forever
The T5 model is large (~2GB). First run will download and cache it.

### CORS errors
Flask-CORS is already configured in app.py for development.

### Port already in use
Change port in `app.py`:
```python
app.run(debug=True, port=5001)
```

## Future Enhancements

- [ ] Database to save favorite anagrams
- [ ] User accounts for anagram history
- [ ] Share results on social media
- [ ] Leaderboard for best anagrams
- [ ] Dark mode toggle
- [ ] Multiple language support
- [ ] Export anagrams as PDF
- [ ] Real-time collaboration

## Original Project

Built on top of the original name-anagram-generator project with the following improvements:

- **User Experience**: Interactive swiping instead of terminal prompts
- **Visualization**: Beautiful card-based design with animations
- **Accessibility**: Mobile-friendly responsive design
- **Performance**: Optimized API for web delivery
- **Modularity**: Clean separation of frontend and backend

## License

Same as original project

## Credits

- Original anagram generation logic from the anagram module
- T5 transformer model from Hugging Face
- Modern UI/UX design patterns
- Built with Copilot SDK in VS Code

---

Enjoy finding the perfect anagram for your name! ✨
