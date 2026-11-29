"""
Crop Disease Helper - a small AI agent.

How it works (explain this to the judges):
  1. DETECT   - find which crop the farmer is talking about
  2. SEARCH   - tool: rank diseases in our own dataset using TF-IDF similarity
  3. DECIDE   - not sure? ask a follow-up question. Sure? give the answer.
  4. ANSWER   - Gemini (free API) writes the advice using ONLY the matched records.
                No API key or no internet? A template writes it instead.

Run:  python app.py
"""
import os
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = pd.read_csv(os.path.join(HERE, "disease_data.csv")).fillna("")
CROPS = sorted(DATA["crop"].str.lower().unique())

# ---------- Settings you can tune (evaluate.py helps you pick values) ----------
MIN_SCORE = 0.06      # best match below this -> "I can't match this"
CONFIDENT = 0.25      # best match below this -> not sure enough yet, ask a follow-up question
AMBIGUITY = 0.75      # if 2nd-best score > 75% of best -> two diseases look alike, ask a follow-up
MAX_FOLLOWUPS = 2     # never ask more than this many follow-ups
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")  # check AI Studio for the current free model name

ALIASES = {
    "rice": ["rice", "paddy", "dhan"],
    "tomato": ["tomato", "tomatoes", "tamatar"],
    "potato": ["potato", "potatoes", "aloo"],
}

# ---------- Text processing ----------
STOP = set(
    "a an the of on in at to and or is are was were it its my our has have had "
    "with from by for that this there very some been after then i we you".split()
)


def tokenize(text):
    """Lowercase, drop filler words, and trim endings (spots -> spot, wilting -> wilt)."""
    out = []
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in STOP:
            continue
        if w == "leaves":
            w = "leaf"
        for suffix in ("ing", "ed", "es", "s"):
            if len(w) > 4 and w.endswith(suffix):
                w = w[: -len(suffix)]
                break
        out.append(w)
    return out


DOCS = (DATA["symptoms"] + " " + DATA["favourable_conditions"]).tolist()
VECTORIZER = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False, ngram_range=(1, 2))
MATRIX = VECTORIZER.fit_transform(DOCS)


# ---------- TOOLS the agent can use ----------
def detect_crop(text):
    """TOOL 1: find a crop name (or local word like 'paddy') in the text."""
    words = set(re.findall(r"[a-z]+", text.lower()))
    for crop in CROPS:
        if words & set(ALIASES.get(crop, [crop])):
            return crop
    return None


def search_diseases(symptoms, crop=None, top_k=3):
    """TOOL 2: rank diseases for a symptom description. Returns [(score, record), ...]."""
    scores = cosine_similarity(VECTORIZER.transform([symptoms]), MATRIX)[0]
    results = []
    for i, score in enumerate(scores):
        if crop and DATA.loc[i, "crop"].lower() != crop:
            continue
        results.append((float(score), DATA.loc[i].to_dict()))
    results.sort(key=lambda r: r[0], reverse=True)
    return results[:top_k]


# ---------- Answer writers ----------
def template_answer(matches):
    """Offline answer: no AI model needed, so the demo never fails."""
    _, top = matches[0]
    text = (
        f"### Most likely: {top['disease']} ({top['crop']})\n"
        f"**Cause:** {top['cause_type']}\n\n"
        f"**Why it fits:** {top['symptoms']}.\n\n"
        f"**What to do now (organic / cultural first):** {top['organic_cultural_remedy']}.\n\n"
        f"**If it gets worse:** {top['chemical_remedy']}.\n\n"
        f"**Prevention:** {top['prevention']}."
    )
    others = [m["disease"] for _, m in matches[1:]]
    if others:
        text += f"\n\n*Also possible:* {', '.join(others)}."
    return text + "\n\n*Please confirm with your local agriculture extension officer before spraying anything.*"


def gemini_answer(description, crop, matches):
    """Ask Gemini to write the advice, grounded ONLY in our matched records."""
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    try:
        from google import genai

        records = "\n\n".join(
            f"Record {n}: {m['disease']} - {m['cause_type']} (crop: {m['crop']})\n"
            f"Signs: {m['symptoms']}\nFavoured by: {m['favourable_conditions']}\n"
            f"Organic/cultural remedy: {m['organic_cultural_remedy']}\n"
            f"Chemical remedy: {m['chemical_remedy']}\nPrevention: {m['prevention']}"
            for n, (_, m) in enumerate(matches, 1)
        )
        prompt = f"""You are a careful crop-health assistant for farmers and students.
Use ONLY the knowledge-base records below. If they do not fit the description, say so honestly.
Never invent chemical names or doses. Use simple language.

Crop: {crop}
Farmer's description: {description}

{records}

Write a short answer (under 180 words) with these parts:
1. Most likely cause, and why it matches what the farmer described
2. Other possibilities (one line)
3. What to do now: organic/cultural steps first, chemicals only as a last resort, no doses
4. How to prevent it next season
End with: "Please confirm with your local agriculture extension officer before spraying." """
        client = genai.Client(api_key=key)
        return client.models.generate_content(model=GEMINI_MODEL, contents=prompt).text
    except Exception as err:  # no internet, quota used up, wrong model name...
        print("Gemini unavailable, using offline answer:", err)
        return None


# ---------- The agent ----------
def agent(messages):
    """messages = everything the farmer has typed so far. Returns (reply, trace)."""
    text = " ".join(messages)
    trace = []

    crop = detect_crop(text)
    trace.append(f"Step 1 - crop detected: {crop or 'none'}")
    if not crop:
        return "Which crop is affected? I currently know about: " + ", ".join(CROPS) + ".", trace

    matches = search_diseases(text, crop)
    trace.append("Step 2 - searched my dataset: " + ", ".join(f"{m['disease']} ({s:.2f})" for s, m in matches))

    best = matches[0][0]
    if best < MIN_SCORE:
        trace.append("Step 3 - no good match, asking for more detail")
        return (
            "I could not match that to a disease I know. Could you describe which part of the plant is affected "
            "(leaf, stem, fruit, tuber), the colour and shape of the marks, and the recent weather?",
            trace,
        )

    followups_so_far = len(messages) - 1
    ambiguous = len(matches) > 1 and matches[1][0] > AMBIGUITY * best
    unsure = ambiguous or best < CONFIDENT
    if unsure and len(matches) > 1 and followups_so_far < MAX_FOLLOWUPS:
        a, b = matches[0][1], matches[1][1]
        trace.append(f"Step 3 - not sure yet ({a['disease']} vs {b['disease']}), asking a follow-up")
        return (
            f"I am not fully sure yet. It could be **{a['disease']}** or **{b['disease']}**. To tell them apart:\n\n"
            f"- {a['check_question']}\n- {b['check_question']}\n\n"
            "Please reply in a sentence describing what you see.",
            trace,
        )

    trace.append("Step 3 - confident enough, writing the answer")
    answer = gemini_answer(text, crop, matches)
    trace.append("Step 4 - answer written by Gemini using only my dataset" if answer else "Step 4 - offline template answer")
    return answer or template_answer(matches), trace


# ---------- Chat interface ----------
def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return content.get("text", "")
    if isinstance(content, (list, tuple)):
        return " ".join(_text(c) for c in content)
    return ""


def user_messages(history):
    """Works with both old and new Gradio history formats."""
    msgs = []
    for turn in history:
        if isinstance(turn, dict):
            if turn.get("role") == "user":
                msgs.append(_text(turn.get("content")))
        elif isinstance(turn, (list, tuple)) and turn:
            msgs.append(_text(turn[0]))
    return msgs


def build_ui():
    import gradio as gr

    def respond(message, history):
        reply, trace = agent(user_messages(history) + [message])
        steps = "\n".join(f"> {t}  " for t in trace)
        return f"{reply}\n\n---\n> **How I decided**  \n{steps}"

    return gr.ChatInterface(
        respond,
        title="🌾 Crop Disease Helper",
        description=(
            "Tell me the crop and describe what you see (rice, tomato or potato). "
            "Click the clear/new chat button before starting a different plant. "
            "This is a student project: always confirm with a local agriculture expert."
        ),
        examples=[
            "My tomato leaves have brown spots with rings like a target on the old leaves",
            "Paddy leaves have diamond shaped spots with grey centre",
            "Potato tubers have rough corky patches but the plant looks healthy",
        ],
    )


if __name__ == "__main__":
    build_ui().launch(
        server_name="0.0.0.0",
        server_port=7860
    )
