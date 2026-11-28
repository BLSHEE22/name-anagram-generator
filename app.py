from flask import Flask, render_template, request, jsonify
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
                    w.upper() if w in ALL_CAPS_WORDS else w.title() for w in c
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
    return render_template("index.html")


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

        return jsonify({"anagrams": anagrams, "name": name})

    except Exception as e:
        logger.error(f"Error: {e}")
        return jsonify({"error": str(e), "anagrams": []}), 500


@app.route("/api/rank-anagrams", methods=["POST"])
def rank_anagrams():
    """Rank anagrams by score"""
    try:
        data = request.json
        name = data.get("name", "").strip()
        anagrams = data.get("anagrams", [])

        if not anagrams:
            return jsonify({"error": "No anagrams to rank", "ranked": []})

        logger.info(f"Ranking {len(anagrams)} anagrams for: {name}")

        # Score anagrams
        scored_anagrams = finalize_scores(
            name, anagrams, model, tokenizer, batch_size=max(len(anagrams), 5), beautify=True
        )
        
        # Sort by score
        ranked = sorted(scored_anagrams, key=lambda x: x[1], reverse=True)[
            : min(100, len(anagrams))
        ]

        # Format response
        result = [{"anagram": a[0], "score": round(a[1], 2)} for a in ranked]

        return jsonify({"ranked": result})

    except Exception as e:
        logger.error(f"Error ranking anagrams: {e}")
        return jsonify({"error": str(e), "ranked": []}), 500


if __name__ == "__main__":
    app.run(debug=True, port=8000)
