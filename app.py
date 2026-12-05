from flask import Flask, render_template, request, jsonify, Response
from flask_cors import CORS
from collections import Counter
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from anagram.generator import (
    generate_top_anagrams,
    finalize_scores,
    filter_valid_words,
    load_words,
    normalize,
    VALID_TWO_LETTER_WORDS,
    ALL_CAPS_WORDS,
)
import sys
import time
from config import *
import logging
import json

app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load model and words at startup
logger.info("Loading model and words...")
words = load_words()
model_path = "./anagram_model"
model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)
logger.info("Model and words loaded successfully!")

# Session storage for active anagram searches
sessions = {}


def validate(name, anagram):
    """Validate that anagram contains exact same letters as name"""
    sorted_a = sorted([b.lower() for b in anagram if b.isalpha()])
    sorted_name = sorted([c.lower() for c in name if c.isalpha()])
    return sorted_a == sorted_name


def apply_intelligent_casing(word, original_name):
    """
    Apply intelligent casing to a word based on original name pattern.
    
    Strategy:
    1. Check if this word appears in the original name (case-insensitive)
    2. If found, use that word's exact casing from the original name
    3. Otherwise, use title case (capitalize first letter only)
    
    This preserves proper nouns like "McCaffrey", "McDonald", "III", etc.
    """
    # Build a case-sensitive lookup of words from original name (lowercase as key)
    original_words = original_name.split()
    for orig_word in original_words:
        if orig_word.lower() == word.lower():
            # Found this word in the original name, use its exact casing
            return orig_word
    
    # Word not found in original, use title case
    # Only capitalize the first letter, leave the rest as-is to preserve structure
    return word[0].upper() + word[1:].lower() if word else word


def process_anagrams(name):
    """Generate top anagrams for a given name"""
    all_anagrams = []
    top_anagrams_dict = {}

    # Get valid word dictionary
    valid_word_dict = filter_valid_words(
        name, words, Counter(normalize(name)), len(name)
    )
    search_strategy = [(key, len(value)) for key, value in valid_word_dict.items()]

    # Search for anagrams
    for search_pair in search_strategy[: min(len(search_strategy), 10)]:
        first_word_length = search_pair[0]

        # Stop if we have enough non-empty groups
        if len({key: value for key, value in top_anagrams_dict.items() if value}.keys()) >= MIN_NON_EMPTY_GROUPS:
            break

        # Generate anagrams
        try:
            top_anagrams = generate_top_anagrams(
                name,
                model,
                tokenizer,
                time_limit=SEARCH_TIME_LIMIT,
                top_n=10,
                beam=BEAM_SIZE,
                limit=200,
                baseline_words=5,
                first_word_length=first_word_length,
            )
        except Exception as e:
            logger.error(f"Error generating anagrams: {e}")
            top_anagrams = []

        # Filter and format anagrams
        unique_phrases_this_round = set([frozenset(a.split()) for a in top_anagrams])
        top_anagrams = [
            a.title()
            for a in top_anagrams
            if frozenset(a.split()) not in all_anagrams
        ]

        if all("[" not in a for a in top_anagrams) and top_anagrams:
            top_anagrams_condensed = [
                frozenset(
                    w.upper() if w in ALL_CAPS_WORDS else apply_intelligent_casing(w, name) for w in c
                )
                for c in {
                    frozenset(b.split())
                    for b in (a.lower() for a in top_anagrams)
                }
            ]
            top_anagrams_condensed = [" ".join(p) for p in top_anagrams_condensed]

            top_anagrams_formatted = []
            for a in top_anagrams_condensed:
                if validate(name, a):
                    all_anagrams.append(frozenset([b.lower() for b in a.split()]))
                    top_anagrams_formatted.append(a)

            top_anagrams_dict[first_word_length] = top_anagrams_formatted
        else:
            top_anagrams_dict[first_word_length] = []

    # Flatten all anagrams
    all_formatted_anagrams = []
    for anagrams in top_anagrams_dict.values():
        all_formatted_anagrams.extend(anagrams)

    return all_formatted_anagrams


@app.route("/")
def index():
    return render_template("index.html", max_single_column_items=MAX_SINGLE_COLUMN_ITEMS)


@app.route("/api/generate-anagrams", methods=["POST"])
def generate_anagrams():
    """Generate anagrams for a given name"""
    try:
        data = request.json
        name = data.get("name", "").strip()

        if not name or len(normalize(name)) < 4:
            return (
                jsonify(
                    {
                        "error": "Please enter a name with at least 4 letters",
                        "anagrams": [],
                    }
                ),
                400,
            )

        logger.info(f"Generating anagrams for: {name}")
        anagrams = process_anagrams(name)

        if not anagrams:
            return jsonify(
                {"error": "No anagrams found. Try a longer name!", "anagrams": []}
            )

        # Score the anagrams immediately
        scored_anagrams = finalize_scores(
            name,
            anagrams,
            model,
            tokenizer,
        )
        
        # Return anagrams with scores
        anagrams_with_scores = [{"anagram": a[0], "score": round(a[1], 2)} for a in scored_anagrams]

        return jsonify({"anagrams": anagrams_with_scores, "name": name})

    except Exception as e:
        logger.error(f"Error: {e}")
        return jsonify({"error": str(e), "anagrams": []}), 500


def process_anagrams_streaming(name, max_anagrams=10000):
    """Generate anagrams as they are found, yielding them incrementally. Stop at max_anagrams."""
    all_anagrams = []
    top_anagrams_dict = {}
    anagram_count = 0

    # Get valid word dictionary
    valid_word_dict = filter_valid_words(
        name, words, Counter(normalize(name)), len(name)
    )
    search_strategy = [(key, len(value)) for key, value in valid_word_dict.items()]

    # Search for anagrams
    for search_pair in search_strategy[: min(len(search_strategy), 10)]:
        first_word_length = search_pair[0]

        # Stop if we have enough non-empty groups
        if len({key: value for key, value in top_anagrams_dict.items() if value}.keys()) >= MIN_NON_EMPTY_GROUPS:
            break

        # Stop if we've reached max anagrams
        if anagram_count >= max_anagrams:
            break

        # Yield a marker indicating we're starting to search this word length
        yield (None, first_word_length)

        # Generate anagrams
        try:
            top_anagrams = generate_top_anagrams(
                name,
                model,
                tokenizer,
                time_limit=SEARCH_TIME_LIMIT,
                top_n=10,
                beam=BEAM_SIZE,
                limit=200,
                baseline_words=5,
                first_word_length=first_word_length,
            )
        except Exception as e:
            logger.error(f"Error generating anagrams: {e}")
            top_anagrams = []

        # Filter and format anagrams
        unique_phrases_this_round = set([frozenset(a.split()) for a in top_anagrams])
        top_anagrams = [
            a.title()
            for a in top_anagrams
            if frozenset(a.split()) not in all_anagrams
        ]

        if all("[" not in a for a in top_anagrams) and top_anagrams:
            top_anagrams_condensed = [
                frozenset(
                    w.upper() if w in ALL_CAPS_WORDS else apply_intelligent_casing(w, name) for w in c
                )
                for c in {
                    frozenset(b.split())
                    for b in (a.lower() for a in top_anagrams)
                }
            ]
            top_anagrams_condensed = [" ".join(p) for p in top_anagrams_condensed]

            top_anagrams_formatted = []
            for a in top_anagrams_condensed:
                if validate(name, a):
                    all_anagrams.append(frozenset([b.lower() for b in a.split()]))
                    top_anagrams_formatted.append(a)
                    # Yield anagrams as they are found with current search length
                    yield (a, first_word_length)
                    anagram_count += 1
                    # Stop if we've reached max anagrams
                    if anagram_count >= max_anagrams:
                        return

            top_anagrams_dict[first_word_length] = top_anagrams_formatted
        else:
            top_anagrams_dict[first_word_length] = []


@app.route("/api/generate-anagrams-stream", methods=["POST"])
def generate_anagrams_stream():
    """Stream anagrams as they are generated with progress by word length"""
    try:
        data = request.json
        name = data.get("name", "").strip()

        if not name or len(normalize(name)) < 4:
            return (
                jsonify(
                    {
                        "error": "Please enter a name with at least 4 letters",
                        "anagrams": [],
                    }
                ),
                400,
            )

        logger.info(f"Streaming anagrams for: {name}")

        def generate():
            # First, yield an initial message
            yield f"data: {json.dumps({'type': 'start', 'name': name})}\n\n"
            
            # Collect anagrams as they are streamed, grouped by word length
            anagrams_list = []
            progress_by_length = {}  # Track count by longest word length
            current_search_length = None  # Track the current max word length being searched
            
            for anagram, search_length in process_anagrams_streaming(name):
                # Handle search length marker (None anagram means new search length)
                if anagram is None:
                    current_search_length = search_length
                    yield f"data: {json.dumps({'type': 'search_length', 'current_length': current_search_length})}\n\n"
                    continue
                
                anagrams_list.append(anagram)
                
                # Calculate longest word length in this anagram
                longest_word = max(len(word) for word in anagram.split())
                if longest_word not in progress_by_length:
                    progress_by_length[longest_word] = 0
                progress_by_length[longest_word] += 1
                
                # Yield each anagram as found with progress
                yield f"data: {json.dumps({'type': 'anagram', 'anagram': anagram, 'longest_word': longest_word})}\n\n"
                
                # Yield progress update with category breakdown
                yield f"data: {json.dumps({'type': 'progress', 'total': len(anagrams_list), 'by_length': progress_by_length})}\n\n"
            
            # Score all collected anagrams
            if anagrams_list:
                try:
                    scored_anagrams = finalize_scores(
                        name,
                        anagrams_list,
                        model,
                        tokenizer,
                    )
                    # Yield completed scores
                    for scored in scored_anagrams:
                        yield f"data: {json.dumps({'type': 'scored', 'anagram': scored[0], 'score': round(scored[1], 2)})}\n\n"
                except Exception as e:
                    logger.error(f"Error scoring anagrams: {e}")
            
            # Send completion message
            yield f"data: {json.dumps({'type': 'complete', 'total': len(anagrams_list)})}\n\n"

        return Response(generate(), mimetype="text/event-stream", headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        })

    except Exception as e:
        logger.error(f"Error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/rank-anagrams", methods=["POST"])
def rank_anagrams():
    """Rank anagrams using their existing scores"""
    try:
        data = request.json
        name = data.get("name", "").strip()
        anagrams_data = data.get("anagrams", [])

        if not anagrams_data:
            return jsonify({"error": "No anagrams to rank", "ranked": []})

        logger.info(f"Ranking {len(anagrams_data)} anagrams for: {name}")

        # Extract anagram objects with scores
        ranked_anagrams = []
        for item in anagrams_data:
            if isinstance(item, dict):
                ranked_anagrams.append({
                    "anagram": item.get("anagram", ""),
                    "score": item.get("score", 0)
                })
            else:
                # If it's just a string, include it without a score
                ranked_anagrams.append({
                    "anagram": item,
                    "score": 0
                })
        
        # Score with the model if any anagrams are unscored (e.g. search stopped early)
        if any(not a["score"] for a in ranked_anagrams):
            texts = list(dict.fromkeys(a["anagram"] for a in ranked_anagrams if a["anagram"]))
            scored = finalize_scores(name, texts, model, tokenizer)
            ranked_anagrams = [
                {"anagram": p, "score": round(s, 2)} for p, s in scored
            ]

        # Sort by score
        ranked = sorted(ranked_anagrams, key=lambda x: x.get("score", 0), reverse=True)[
            : min(100, len(ranked_anagrams))
        ]

        # Format response
        result = [{"anagram": a["anagram"], "score": a["score"]} for a in ranked]

        return jsonify({"ranked": result})

    except Exception as e:
        logger.error(f"Error ranking anagrams: {e}")
        return jsonify({"error": str(e), "ranked": []}), 500


if __name__ == "__main__":
    app.run(debug=True, port=8000)
