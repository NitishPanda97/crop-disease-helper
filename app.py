"""
Crop Disease Helper v2 - multilingual AI agent (English / Hindi / Odia).

Pipeline (explain this to the judges):
  0. TRANSLATE - Hindi/Odia text is translated to English by Gemini (free API)
  1. DETECT    - which crop? (English, Hindi, Odia and local names all work)
  2. SEARCH    - tool: rank diseases in our own dataset using TF-IDF similarity
  3. DECIDE    - not sure? ask a follow-up question. Sure? give the answer.
  4. ANSWER    - Gemini writes the advice in the farmer's language using ONLY the matched
                 records. No API key or internet? A template answers in English instead.

Run:  python app.py
"""
import os
import re
import time
from google.genai import types  # Add this to your imports at the top
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed; env vars must be set manually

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
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
LANGS = {"English": "en", "हिन्दी (Hindi)": "hi", "ଓଡ଼ିଆ (Odia)": "or"}
LANG_NAME = {"en": "English", "hi": "Hindi", "or": "Odia"}

# Every name a farmer might use for a crop. When you add a new crop to the CSV, add it here too.
ALIASES = {
    "rice": ["rice", "paddy", "dhan", "chawal", "धान", "चावल", "ଧାନ", "ଚାଉଳ"],
    "wheat": ["wheat", "gehu", "gehun", "गेहूं", "गेहूँ", "ଗହମ"],
    "maize": ["maize", "corn", "makka", "मक्का", "ମକା"],
    "tomato": ["tomato", "tomatoes", "tamatar", "टमाटर", "ଟମାଟୋ", "ଟମାଟର"],
    "potato": ["potato", "potatoes", "aloo", "alu", "आलू", "ଆଳୁ"],
    "brinjal": ["brinjal", "eggplant", "aubergine", "baingan", "बैंगन", "ବାଇଗଣ"],
    "chilli": ["chilli", "chili", "chilly", "chillies", "mirch", "मिर्च", "ଲଙ୍କା"],
    "okra": ["okra", "bhindi", "ladyfinger", "भिंडी", "ଭେଣ୍ଡି"],
    "groundnut": ["groundnut", "peanut", "peanuts", "moongfali", "मूंगफली", "ଚିନାବାଦାମ"],
    "cotton": ["cotton", "kapas", "कपास", "କପା", "ତୁଳା"],
    "sugarcane": ["sugarcane", "ganna", "गन्ना", "ଆଖୁ"],
    "banana": ["banana", "bananas", "kela", "केला", "କଦଳୀ"],
    "mango": ["mango", "mangoes", "aam", "आम", "ଆମ୍ବ"],
    "onion": ["onion", "onions", "pyaz", "प्याज", "प्याज़", "ପିଆଜ"],
}
CROP_LOCAL = {  # (Hindi, Odia) names shown to the farmer
    "rice": ("धान", "ଧାନ"), "wheat": ("गेहूँ", "ଗହମ"), "maize": ("मक्का", "ମକା"),
    "tomato": ("टमाटर", "ଟମାଟୋ"), "potato": ("आलू", "ଆଳୁ"), "brinjal": ("बैंगन", "ବାଇଗଣ"),
    "chilli": ("मिर्च", "ଲଙ୍କା"), "okra": ("भिंडी", "ଭେଣ୍ଡି"), "groundnut": ("मूंगफली", "ଚିନାବାଦାମ"),
    "cotton": ("कपास", "କପା"), "sugarcane": ("गन्ना", "ଆଖୁ"), "banana": ("केला", "କଦଳୀ"),
    "mango": ("आम", "ଆମ୍ବ"), "onion": ("प्याज़", "ପିଆଜ"),
}

# Fixed messages. Have a native speaker check the Hindi and Odia wording before the exhibition.
UI = {
    "en": {
        "ask_crop": "Which crop is affected? I currently know about: {crops}.",
        "no_match": "I could not match that to a disease I know. Could you describe which part of the plant is affected (leaf, stem, fruit, tuber), the colour and shape of the marks, and the recent weather?",
        "needs_internet": "",
        "followup_intro": "I am not fully sure yet. It could be **{a}** or **{b}**. To tell them apart:",
        "followup_outro": "Please reply in a sentence describing what you see.",
        "safety": "Please confirm with your local agriculture extension officer before spraying anything.",
        "offline_note": "",
        "how": "How I decided",
    },
    "hi": {
        "ask_crop": "कौन सी फ़सल प्रभावित है? मैं अभी इन फ़सलों के बारे में जानता हूँ: {crops}।",
        "no_match": "मैं इसे किसी जानी-पहचानी बीमारी से नहीं मिला पाया। कृपया बताइए कि पौधे का कौन सा हिस्सा प्रभावित है (पत्ती, तना, फल, कंद), निशानों का रंग और आकार कैसा है, और हाल का मौसम कैसा रहा है?",
        "needs_internet": "हिन्दी समझने के लिए इंटरनेट और API कुंजी चाहिए। अभी कृपया अंग्रेज़ी में लिखें।",
        "followup_intro": "मुझे अभी पूरा यक़ीन नहीं है। यह **{a}** या **{b}** हो सकता है। इनमें फ़र्क़ करने के लिए:",
        "followup_outro": "कृपया एक वाक्य में बताइए कि आपको क्या दिख रहा है।",
        "safety": "कोई भी दवा छिड़कने से पहले कृपया अपने स्थानीय कृषि विस्तार अधिकारी से पुष्टि कर लें।",
        "offline_note": "(इंटरनेट या API कुंजी उपलब्ध न होने के कारण उत्तर अंग्रेज़ी में दिखाया गया है।)",
        "how": "मैंने कैसे तय किया",
    },
    "or": {
        "ask_crop": "କେଉଁ ଫସଲ ପ୍ରଭାବିତ ହୋଇଛି? ମୁଁ ବର୍ତ୍ତମାନ ଏହି ଫସଲଗୁଡ଼ିକ ବିଷୟରେ ଜାଣେ: {crops}।",
        "no_match": "ମୁଁ ଏହାକୁ ମୋର ଜଣାଥିବା କୌଣସି ରୋଗ ସହ ମିଶାଇ ପାରିଲି ନାହିଁ। ଦୟାକରି କହନ୍ତୁ ଗଛର କେଉଁ ଅଂଶ ପ୍ରଭାବିତ (ପତ୍ର, କାଣ୍ଡ, ଫଳ, କନ୍ଦ), ଦାଗର ରଙ୍ଗ ଓ ଆକାର କିପରି, ଏବଂ ସମ୍ପ୍ରତି ପାଗ କିପରି ଥିଲା?",
        "needs_internet": "ଓଡ଼ିଆ ବୁଝିବା ପାଇଁ ଇଣ୍ଟରନେଟ୍ ଓ API କି ଆବଶ୍ୟକ। ବର୍ତ୍ତମାନ ଦୟାକରି ଇଂରାଜୀରେ ଲେଖନ୍ତୁ।",
        "followup_intro": "ମୁଁ ଏବେ ବି ପୂର୍ଣ୍ଣ ନିଶ୍ଚିତ ନୁହେଁ। ଏହା **{a}** କିମ୍ବା **{b}** ହୋଇପାରେ। ଏହାର ପାର୍ଥକ୍ୟ ଜାଣିବା ପାଇଁ:",
        "followup_outro": "ଦୟାକରି ଆପଣ ଯାହା ଦେଖୁଛନ୍ତି ତାହା ଏକ ବାକ୍ୟରେ ଲେଖନ୍ତୁ।",
        "safety": "କୌଣସି ଔଷଧ ସ୍ପ୍ରେ କରିବା ପୂର୍ବରୁ ଦୟାକରି ଆପଣଙ୍କ ସ୍ଥାନୀୟ କୃଷି ସମ୍ପ୍ରସାରଣ ଅଧିକାରୀଙ୍କ ସହ ଯାଞ୍ଚ କରନ୍ତୁ।",
        "offline_note": "(ଇଣ୍ଟରନେଟ୍ କିମ୍ବା API କି ଉପଲବ୍ଧ ନ ଥିବାରୁ ଉତ୍ତର ଇଂରାଜୀରେ ଦିଆଯାଇଛି।)",
        "how": "ମୁଁ କିପରି ନିଷ୍ପତ୍ତି ନେଲି",
    },
}

# ---------- Text processing ----------
STOP = set(
    "a an the of on in at to and or is are was were it its my our has have had "
    "with from by for that this there very some been after then i we you".split()
)
SYNONYMS = {  # words that mean the same thing for our purpose
    "dot": "spot", "mark": "spot", "blotch": "spot", "speck": "spot", "worm": "caterpillar",
    "rotten": "rot", "burnt": "burn", "withered": "wilt", "droop": "wilt",
    # Add these new synonyms to catch translations:
    "concentric": "target", "ring": "target", "circle": "target", 
    "circular": "spot", "target-like": "target"
}

def tokenize(text):
    """Lowercase, drop filler words, trim endings (spots -> spot, flies -> fly, wilting -> wilt)."""
    out = []
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in STOP:
            continue
        if w == "leaves":
            w = "leaf"
        elif len(w) > 4 and (w.endswith("ies") or w.endswith("ied")):
            w = w[:-3] + "y"
        else:
            for suffix in ("ing", "ed", "es", "s"):
                if len(w) > 4 and w.endswith(suffix):
                    w = w[: -len(suffix)]
                    if len(w) > 3 and w[-1] == w[-2] and w[-1] in "bdgmnprt":
                        w = w[:-1]  # rotting -> rott -> rot
                    break
        out.append(SYNONYMS.get(w, w))
    return out


DOCS = (DATA["symptoms"] + " " + DATA["favourable_conditions"]).tolist()
VECTORIZER = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False, ngram_range=(1, 2))
MATRIX = VECTORIZER.fit_transform(DOCS)


# ---------- TOOLS the agent can use ----------
def _is_odia(s):
    return any("\u0b00" <= ch <= "\u0b7f" for ch in s)


def detect_crop(text):
    """TOOL 1: find a crop name in English, Hindi, Odia or a local word like 'paddy'."""
    tokens = [t for t in re.split(r"[\s,;:.!?()\"'।|/\-]+", text.lower()) if t]
    # Check from the end to the beginning so the most recently mentioned crop wins
    for tok in reversed(tokens):
        for crop in CROPS:
            for alias in ALIASES.get(crop, [crop]):
                if (tok.startswith(alias) if _is_odia(alias) else tok == alias):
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




# Ordered fallback list — all are currently free-tier models.
# See https://ai.google.dev/gemini-api/docs/pricing
FALLBACK_MODELS = [
    GEMINI_MODEL,             # your primary choice
    "gemini-3.5-flash-lite",  # lighter, often less loaded
    "gemini-3.1-flash-lite",  # older, very stable
    "gemini-2.5-flash",       # last-resort legacy option
]



def _gemini(prompt):
    """Call Gemini, auto-selecting a valid available model to avoid 404s."""
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return None

    try:
        from google import genai
    except ImportError:
        print("google-genai not installed.")
        return None

    client = genai.Client(api_key=key)

    try:
        # Dynamically fetch valid models for this specific API key
        available_models = [
            m.name.replace("models/", "") 
            for m in client.models.list() 
            if "flash" in m.name.lower()
        ]
        if not available_models:
            print("No flash models available for this API key.")
            return None
    except Exception as e:
        print(f"Could not list models: {e}")
        return None

    # Prioritize lighter, more stable models first to avoid 503 spikes
    priority_order = [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-2.5-flash"
    ]
    
    # Sort the API's available models by our priority list
    sorted_models = sorted(
        available_models,
        key=lambda m: priority_order.index(m) if m in priority_order else 99
    )

    for model in sorted_models:
        try:
            print(f"Attempting {model}...")
            response = client.models.generate_content(model=model, contents=prompt)
            if response.text:
                print(f"✓ Success with {model}")
                return response.text.strip()
        except Exception as err:
            print(f"❌ {model} failed: {str(err)[:100]}...")
            
    print("All available models failed.")
    return None


_CACHE = {}  # remembers translations so we do not spend free-tier quota twice


def translate(text, lang, to_english):
    """TOOL 3: translate between English and Hindi/Odia with Gemini."""
    key = (text, lang, to_english)
    if key in _CACHE:
        return _CACHE[key]
    if to_english:
        prompt = (
            f"Translate this message from a farmer describing a sick crop from {LANG_NAME[lang]} into simple English. "
            "Keep every symptom, colour, plant part, insect and weather detail. Output only the translation.\n\n"
            f"Message: {text}"
        )
    else:
        prompt = (
            f"Translate into simple, natural {LANG_NAME[lang]} for a farmer. Keep markdown bullets and **bold** unchanged. "
            "Output only the translation.\n\n" + text
        )
    out = _gemini(prompt)
    if out:
        _CACHE[key] = out
    return out


# ---------- Answer writers ----------
def template_answer(matches, lang="en"):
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
    text += f"\n\n*{UI['en']['safety']}*"
    if lang != "en":
        text += f"\n\n*{UI[lang]['safety']}*\n\n{UI[lang]['offline_note']}"
    return text


def gemini_answer(description, crop, matches, lang="en"):
    """Ask Gemini to write the advice, grounded ONLY in our matched records."""
    records = "\n\n".join(
        f"Record {n}: {m['disease']} - {m['cause_type']} (crop: {m['crop']})\n"
        f"Signs: {m['symptoms']}\nFavoured by: {m['favourable_conditions']}\n"
        f"Organic/cultural remedy: {m['organic_cultural_remedy']}\n"
        f"Chemical remedy: {m['chemical_remedy']}\nPrevention: {m['prevention']}"
        for n, (_, m) in enumerate(matches, 1)
    )
    prompt = f"""You are a careful crop-health assistant for farmers and students.
Use ONLY the knowledge-base records below. If they do not fit the description, say so honestly.
Never invent chemical names or doses. Use simple words.
Write the whole answer in {LANG_NAME[lang]}. Keep disease names in English in brackets after the local name.

Crop: {crop}
Farmer's description: {description}

{records}

Write a short answer (under 180 words) with these parts:
1. Most likely cause, and why it matches what the farmer described
2. Other possibilities (one line)
3. What to do now: organic/cultural steps first, chemicals only as a last resort, no doses
4. How to prevent it next season
End with a sentence asking the farmer to confirm with the local agriculture extension officer before spraying."""
    return _gemini(prompt)


# ---------- The agent ----------
def agent(messages, lang="en"):
    """messages = everything the farmer has typed so far. Returns (reply, trace)."""
    lang = lang if lang in UI else "en"
    ui = UI[lang]
    trace = []

    # Step 0: understand Hindi/Odia by translating to English
    if lang != "en":
        translated = [translate(m, lang, to_english=True) for m in messages]
        translated_ok = all(t is not None for t in translated)
        english = [t or m for t, m in zip(translated, messages)]
        trace.append(
            f"Step 0 - {LANG_NAME[lang]} understood as: \"{english[-1]}\"" if translated_ok
            else "Step 0 - translation unavailable (no API key or internet), using the text as typed"
        )
    else:
        english, translated_ok = messages, True
    text_en = " ".join(english)

    crop = detect_crop(" ".join(english))
    trace.append(f"Step 1 - crop detected: {crop or 'none'}")
    if not crop:
        names = ", ".join(
            c if lang == "en" else f"{CROP_LOCAL.get(c, (c, c))[0 if lang == 'hi' else 1]} ({c})" for c in CROPS
        )
        return ui["ask_crop"].format(crops=names), trace

    matches = search_diseases(text_en, crop)
    trace.append("Step 2 - searched my dataset: " + ", ".join(f"{m['disease']} ({s:.2f})" for s, m in matches))

    best = matches[0][0]
    if best < MIN_SCORE:
        trace.append("Step 3 - no good match, asking for more detail")
        return (ui["needs_internet"] if (lang != "en" and not translated_ok) else ui["no_match"]), trace

    followups_so_far = len(messages) - 1
    ambiguous = len(matches) > 1 and matches[1][0] > AMBIGUITY * best
    unsure = ambiguous or best < CONFIDENT
    if unsure and len(matches) > 1 and followups_so_far < MAX_FOLLOWUPS:
        a, b = matches[0][1], matches[1][1]
        trace.append(f"Step 3 - not sure yet ({a['disease']} vs {b['disease']}), asking a follow-up")
        bullets = f"- {a['check_question']}\n- {b['check_question']}"
        if lang != "en":
            bullets = translate(bullets, lang, to_english=False) or bullets
        return f"{ui['followup_intro'].format(a=a['disease'], b=b['disease'])}\n\n{bullets}\n\n{ui['followup_outro']}", trace

    trace.append("Step 3 - confident enough, writing the answer")
    answer = gemini_answer(text_en, crop, matches, lang)
    trace.append(
        f"Step 4 - answer written by Gemini in {LANG_NAME[lang]} using only my dataset" if answer
        else "Step 4 - offline template answer"
    )
    return answer or template_answer(matches, lang), trace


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

    def respond(message, history, language):
        lang = LANGS.get(language, "en")
        reply, trace = agent(user_messages(history) + [message], lang)
        steps = "\n".join(f"> {t}  " for t in trace)
        return f"{reply}\n\n---\n> **{UI[lang]['how']}**  \n{steps}"

    with gr.Blocks(title="Crop Disease Helper") as demo:
        gr.Markdown(
            "# 🌾 Crop Disease Helper\n"
            f"Pick your language, tell me the crop and describe what you see. I know {len(DATA)} problems in {len(CROPS)} crops: "
            + ", ".join(CROPS)
            + ".\n\nClick the clear / new chat button before starting a different plant. "
            "This is a student project: always confirm with a local agriculture expert."
        )
        language = gr.Dropdown(choices=list(LANGS), value="English", label="Language / भाषा / ଭାଷା")
        gr.ChatInterface(
            respond,
            additional_inputs=[language],
            examples=[
                ["My tomato leaves have brown spots with rings like a target on the old leaves", "English"],
                ["Paddy leaves have diamond shaped spots with grey centre", "English"],
                ["मेरे टमाटर के पुराने पत्तों पर भूरे धब्बे हैं जिन पर गोल छल्ले जैसे निशान हैं", "हिन्दी (Hindi)"],
                ["ମୋ ଧାନ ପତ୍ରରେ ଧୂସର ମଝି ଥିବା ବାଦାମୀ ଦାଗ ଦେଖାଯାଉଛି", "ଓଡ଼ିଆ (Odia)"],
            ],
            cache_examples=False,
        )
    return demo


if __name__ == "__main__":
    # 0.0.0.0 and PORT make it work on Render, Hugging Face and your laptop
    build_ui().launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", 7860)))
