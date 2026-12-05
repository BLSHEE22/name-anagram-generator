# ==============
# --- Config ---
# ==============

# model
MODEL_NAME = "t5-small"
MAX_LENGTH = 32


# path to your training data file
DB_PATH = "data/raw/anagrams.csv"


# max number of words placed onto the stack in each pass 
BEAM_SIZE = 12


# duration (s) at which to stop searching and return results
SEARCH_TIME_LIMIT = 30


# number of found anagrams at which to stop searching in current group
MIN_ANAGRAMS = 100


# stop group search once MIN_ANAGRAMS results are found
STOP_GROUP_AFTER_MIN_FOUND = False


# number of non-empty groups found before stopping entire search
MIN_NON_EMPTY_GROUPS = 5


# allow for user editing/reordering of found anagrams
HUMAN_IN_THE_LOOP = False


# allow for user to decide favorite among found anagrams
ASK_USER_FOR_FAVORITE = True


# when enabled, skips all prints except for search duration (s)
JUST_MEASURING_SEARCH_DURATION = False


# UI: maximum number of items to show in single column layout
# if anagram count exceeds this, multiple columns will be used instead
MAX_SINGLE_COLUMN_ITEMS = 7

