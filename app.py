from flask import (
    Flask,
    request,
    jsonify,
    send_from_directory
)

from flask_cors import CORS

import psutil
import time

from rag import (
    get_response,
    conversation_memory
)

# =====================================================
# FLASK APP
# =====================================================

app = Flask(__name__)

CORS(app)

# =====================================================
# SERVER START TIME
# =====================================================

SERVER_START_TIME = time.time()

# =====================================================
# SERVE IMAGES
# =====================================================

@app.route('/images/<path:filename>')
def serve_image(filename):

    return send_from_directory(
        'images',
        filename
    )

# =====================================================
# HOME ROUTE
# =====================================================

@app.route("/")
def home():

    return jsonify({

        "message":
            "🚀 REVA University AI Chatbot Running",

        "status":
            "online"

    })

# =====================================================
# STATUS ROUTE
# =====================================================

@app.route("/status", methods=["GET"])
def status():

    try:

        uptime = (
            time.time() - SERVER_START_TIME
        )

        return jsonify({

            "status":
                "online",

            "cpu_utilization_percent":
                psutil.cpu_percent(),

            "ram_consumption_mb":
                round(
                    psutil.virtual_memory().used
                    / (1024 * 1024),
                    2
                ),

            "uptime_seconds":
                round(uptime, 2),

            "model":
                "all-MiniLM-L6-v2",

            "vector_store_loaded":
                True

        })

    except Exception as e:

        return jsonify({

            "status":
                "error",

            "message":
                str(e)

        }), 500

# =====================================================
# CHAT ROUTE
# =====================================================

@app.route("/chat", methods=["POST"])
def chat():

    try:

        # =================================================
        # GET REQUEST DATA
        # =================================================

        data = request.get_json(
            silent=True
        )

        # =================================================
        # VALIDATE REQUEST
        # =================================================

        if not data:

            return jsonify({

                "reply":
                    "Invalid request.",

                "source":
                    "None"

            }), 400

        # =================================================
        # USER INPUT
        # =================================================

        user_input = data.get(
            "message",
            ""
        ).strip()

        session_id = data.get(
            "session_id",
            "default"
        )

        if not user_input:

            return jsonify({

                "reply":
                    "Message cannot be empty.",

                "source":
                    "None"

            }), 400

        print("\n===================================")
        print("SESSION:", session_id)
        print("USER MESSAGE:", user_input)
        print("===================================")

        # =================================================
        # GET RESPONSE
        # =================================================

        result = get_response(

            user_input,

            session_id=session_id

        )

        # =================================================
        # RETURN RESPONSE
        # =================================================

        return jsonify({

            "reply":

                result.get(
                    "answer",
                    "No answer found"
                ),

            "source":

                result.get(
                    "source",
                    "Unknown"
                ),

            "matched_question":

                result.get(
                    "matched_question",
                    "None"
                ),

            "similarity_score":

                result.get(
                    "similarity_score",
                    0.0
                ),

            "image":

                result.get(
                    "image",
                    ""
                ),

            "link":

                result.get(
                    "link",
                    ""
                )

        })

    # =====================================================
    # ERROR HANDLING
    # =====================================================

    except Exception as e:

        print("\nSERVER ERROR:", e)

        return jsonify({

            "reply":
                "Internal server error",

            "source":
                "Error"

        }), 500

# =====================================================
# CLEAR MEMORY
# =====================================================

@app.route("/clear", methods=["POST"])
def clear_memory():

    try:

        data = request.get_json(
            silent=True
        )

        session_id = data.get(
            "session_id",
            "default"
        )

        if session_id in conversation_memory:

            del conversation_memory[
                session_id
            ]

        return jsonify({

            "status":
                "success",

            "message":
                "Conversation cleared"

        })

    except Exception as e:

        return jsonify({

            "status":
                "error",

            "message":
                str(e)

        }), 500

# =====================================================
# RUN SERVER
# =====================================================

if __name__ == "__main__":

    print("\n===================================")
    print("🚀 STARTING REVA AI CHATBOT")
    print("===================================")

    app.run(

        host="0.0.0.0",

        port=5000,

        debug=True

    )