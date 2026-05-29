import pandas as pd
import numpy as np
import re

from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# =====================================================
# CONVERSATION MEMORY
# =====================================================

conversation_memory = {}

# =====================================================
# LOAD DATASET
# =====================================================

print("Loading dataset...")

df = pd.read_csv(
    "reva_mlops.csv",
    engine="python",
    on_bad_lines="skip"
)

# =====================================================
# REMOVE UNNAMED COLUMNS
# =====================================================

df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

# =====================================================
# CONVERT TO STRING
# =====================================================

df["Questions"] = df["Questions"].astype(str)
df["Answers"] = df["Answers"].astype(str)

questions = df["Questions"].tolist()
answers = df["Answers"].tolist()

# =====================================================
# OPTIONAL IMAGE COLUMN
# =====================================================

if "image" in df.columns:

    images = df["image"].fillna("").tolist()

else:

    images = [""] * len(df)

# =====================================================
# OPTIONAL LINK COLUMN
# =====================================================

if "link" in df.columns:

    links = df["link"].fillna("").tolist()

else:

    links = [""] * len(df)

print("Dataset loaded successfully ✅")

print("Columns:", df.columns)

# =====================================================
# CLEAN TEXT
# =====================================================

def clean_text(text):

    text = str(text).lower()

    # ============================================
    # REMOVE SPECIAL CHARACTERS
    # ============================================

    text = re.sub(
        r"[^a-zA-Z0-9\s]",
        " ",
        text
    )

    # ============================================
    # REMOVE EXTRA SPACES
    # ============================================

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    # ============================================
    # TYPO + WORD NORMALIZATION
    # ============================================

    normalization_map = {

        # placements
        "placements": "placement",
        "placementss": "placement",

        # labs
        "labs": "lab",
        "laboratories": "lab",

        # faculty
        "faculties": "faculty",
        "teachers": "faculty",
        "professors": "faculty",
        "faculity": "faculty",

        # typo corrections
        "facilties": "facilities",
        "addmission": "admission",

        # hostel
        "hostels": "hostel",

        # short forms
        "sv": "swami vivekananda",
        "sir mv": "sir m visvesvaraya",
        "mv": "m visvesvaraya",
        "cv": "c v raman",

        # departments
        "cse": "computer science engineering",
        "ece": "electronics communication engineering",
        "eee": "electrical electronics engineering",
        "aiml": "artificial intelligence machine learning",
        "iot": "internet of things"

    }

    for old, new in normalization_map.items():

        text = text.replace(old, new)

    return text.strip()

# =====================================================
# QUERY EXPANSION
# =====================================================

def expand_query(query):

    synonym_map = {

        "placement": [
            "jobs",
            "salary",
            "package",
            "recruiters",
            "internship"
        ],

        "faculty": [
            "teacher",
            "professor",
            "staff",
            "hod"
        ],

        "hostel": [
            "room",
            "mess",
            "food",
            "accommodation"
        ],

        "admission": [
            "apply",
            "application",
            "cet",
            "counselling"
        ],

        "location": [
            "address",
            "where",
            "place",
            "situated"
        ],

        "lab": [
            "laboratory",
            "research",
            "practical"
        ]

    }

    expanded_query = query

    words = query.split()

    for word in words:

        if word in synonym_map:

            expanded_query += " "

            expanded_query += " ".join(
                synonym_map[word]
            )

    return expanded_query

# =====================================================
# FORMAT ANSWER
# =====================================================

def format_answer(answer):

    answer = str(answer)

    replacements = [

        "📌",
        "📍",
        "💻",
        "🖥️",
        "📡",
        "🏫",
        "🔹",
        "👉",
        "✅",
        "⭐",
        "🔸"

    ]

    for item in replacements:

        answer = answer.replace(
            item,
            ""
        )

    answer = answer.replace("|", "\n")

    parts = re.split(
        r'[\n]+',
        answer
    )

    bullet_points = []

    for part in parts:

        part = part.strip()

        if len(part) > 4:

            bullet_points.append(
                f"• {part}"
            )

    return "\n".join(
        bullet_points
    )

# =====================================================
# LOAD SBERT MODEL
# =====================================================

print("Loading SBERT model...")

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("SBERT model loaded ✅")

# =====================================================
# CLEAN QUESTIONS
# =====================================================

cleaned_questions = [

    clean_text(q)

    for q in questions

]

# =====================================================
# CREATE EMBEDDINGS
# =====================================================

print("Creating embeddings...")

embeddings = model.encode(
    cleaned_questions,
    convert_to_numpy=True
)

print("Embeddings created ✅")

print("Embedding Shape:", embeddings.shape)

# =====================================================
# MAIN FUNCTION
# =====================================================

def get_response(user_query, session_id=None):

    try:

        original_query = user_query

        # =============================================
        # SAVE CONVERSATION MEMORY
        # =============================================

        if session_id not in conversation_memory:

            conversation_memory[session_id] = []

        conversation_memory[session_id].append(
            user_query
        )

        # =============================================
        # CLEAN QUERY
        # =============================================

        user_query = clean_text(
            user_query
        )

        # =============================================
        # EXPAND QUERY
        # =============================================

        user_query = expand_query(
            user_query
        )

        # =============================================
        # USER EMBEDDING
        # =============================================

        user_embedding = model.encode(
            user_query,
            convert_to_numpy=True
        ).reshape(1, -1)

        # =============================================
        # SEMANTIC SCORES
        # =============================================

        semantic_scores = cosine_similarity(
            user_embedding,
            embeddings
        )[0]

        # =============================================
        # GET TOP MATCHES
        # =============================================

        top_indices = np.argsort(
            semantic_scores
        )[-10:][::-1]

        best_index = None
        best_score = 0

        # =============================================
        # HYBRID SEARCH
        # =============================================

        for idx in top_indices:

            dataset_question = cleaned_questions[idx]

            semantic_score = semantic_scores[idx]

            # =========================================
            # FUZZY SCORE
            # =========================================

            fuzzy_score = fuzz.ratio(
                user_query,
                dataset_question
            ) / 100

            # =========================================
            # PARTIAL SCORE
            # =========================================

            partial_score = fuzz.partial_ratio(
                user_query,
                dataset_question
            ) / 100

            # =========================================
            # KEYWORD SCORE
            # =========================================

            query_words = set(
                user_query.split()
            )

            dataset_words = set(
                dataset_question.split()
            )

            overlap = len(
                query_words.intersection(
                    dataset_words
                )
            )

            keyword_score = overlap / max(
                len(query_words),
                1
            )

            # =========================================
            # FINAL SCORE
            # =========================================

            final_score = (

                0.50 * semantic_score +

                0.20 * fuzzy_score +

                0.20 * partial_score +

                0.10 * keyword_score

            )

            if final_score > best_score:

                best_score = final_score
                best_index = idx

        # =============================================
        # DEBUG LOG
        # =============================================

        print("\n===================================")
        print("USER:", original_query)

        if best_index is not None:

            print("MATCH:", questions[best_index])

            print("LINK:", links[best_index])

        print("SCORE:", best_score)
        print("===================================\n")

        # =============================================
        # LOW THRESHOLD FOR EXAM DEMO
        # =============================================

        THRESHOLD = 0.40

        # =============================================
        # RETURN BEST MATCH
        # =============================================

        if best_index is not None and best_score >= THRESHOLD:

            return {

                "answer":
                    format_answer(
                        answers[best_index]
                    ),

                "source":
                    "College Dataset",

                "matched_question":
                    questions[best_index],

                "similarity_score":
                    round(float(best_score), 4),

                "image":
                    str(images[best_index]).strip(),

                "link":
                    str(links[best_index]).strip()

            }

        # =============================================
        # FALLBACK
        # =============================================

        elif best_index is not None:

            return {

                "answer":
                    format_answer(
                        answers[best_index]
                    ),

                "source":
                    "Related Result",

                "matched_question":
                    questions[best_index],

                "similarity_score":
                    round(float(best_score), 4),

                "image":
                    str(images[best_index]).strip(),

                "link":
                    str(links[best_index]).strip()

            }

        # =============================================
        # NO MATCH
        # =============================================

        else:

            return {

                "answer":
                    "• Sorry, I could not find relevant information in the dataset.",

                "source":
                    "No Match",

                "matched_question":
                    "",

                "similarity_score":
                    0.0,

                "image":
                    "",

                "link":
                    ""

            }

    except Exception as e:

        print("RAG ERROR:", e)

        return {

            "answer":
                "• Sorry, something went wrong.",

            "source":
                "Error",

            "matched_question":
                "",

            "similarity_score":
                0.0,

            "image":
                "",

            "link":
                ""

        }