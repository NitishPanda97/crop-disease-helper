"""
Crop Disease Helper v4 - Multimodal AI Agent (Text + Voice Input + Image + Voice Output).
"""
import os
import re
import time
import tempfile

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 1. CONFIGURATION & DATA LOADING
# ==========================================
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "disease_data.csv")

try:
    DATA = pd.read_csv(DATA_PATH).fillna("")
except Exception as e:
    raise RuntimeError(f"Could not load disease_data.csv: {e}")

CROPS = sorted(DATA["crop"].str.lower().unique())

MIN_SCORE = 0.06
CONFIDENT = 0.25
AMBIGUITY = 0.75
MAX_FOLLOWUPS = 2

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
LANGS = {"English": "en", "हिन्दी (Hindi)": "hi", "ଓଡ଼ିଆ (Odia)": "or"}
LANG_NAME = {"en": "English", "hi": "Hindi", "or": "Odia"}

ALIASES = {
    "rice": ["rice", "paddy", "dhan", "chawal", "grain", "grains", "cereal", "धान", "चावल", "ଧାନ", "ଚାଉଳ"],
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

CROP_LOCAL = {
    "rice": ("धान", "ଧାନ"), "wheat": ("गेहूँ", "ଗହମ"), "maize": ("मक्का", "ମକା"),
    "tomato": ("टमाटर", "ଟମାଟୋ"), "potato": ("आलू", "ଆଳୁ"), "brinjal": ("बैंगन", "ବାଇଗଣ"),
    "chilli": ("मिर्च", "ଲଙ୍କା"), "okra": ("भिंडी", "ଭେଣ୍ଡି"), "groundnut": ("मूंगफली", "ଚିନାବାଦାମ"),
    "cotton": ("कपास", "କପା"), "sugarcane": ("गन्ना", "ଆଖୁ"), "banana": ("केला", "କଦଳୀ"),
    "mango": ("आम", "ଆମ୍ବ"), "onion": ("प्याज़", "ପିଆଜ"),
}

UI = {
    "en": {
        "ask_crop": "Which crop is affected? I currently know about: {crops}.",
        "no_match": "I could not match that to a disease I know. Could you describe which part of the plant is affected, the colour, shape, and recent weather?",
        "needs_internet": "To read Hindi/Odia, I need a Gemini API key. Please describe symptoms in English for now.",
        "followup_intro": "I am not fully sure yet. It could be **{a}** or **{b}**. To tell them apart:",
        "followup_outro": "Please reply describing what you see.",
        "safety": "Please confirm with your local agriculture extension officer before spraying anything.",
        "offline_note": "(Gemini API key not configured — advice shown in English.)",
        "how": "How I decided",
    },
    "hi": {
        "ask_crop": "कौन सी फ़सल प्रभावित है? मैं अभी इन फ़सलों के बारे में जानता हूँ: {crops}।",
        "no_match": "मैं इसे किसी जानी-पहचानी बीमारी से नहीं मिला पाया। कृपया बताइए कि पौधे का कौन सा हिस्सा प्रभावित है, निशानों का रंग और आकार कैसा है, और हाल का मौसम कैसा रहा है?",
        "needs_internet": "हिन्दी समझने के लिए इंटरनेट और API कुंजी चाहिए। अभी कृपया अंग्रेज़ी में लिखें।",
        "followup_intro": "मुझे अभी पूरा यक़ीन नहीं है। यह **{a}** या **{b}** हो सकता है। इनमें फ़र्क़ करने के लिए:",
        "followup_outro": "कृपया एक वाक्य में बताइए कि आपको क्या दिख रहा है।",
        "safety": "कोई भी दवा छिड़कने से पहले कृपया अपने स्थानीय कृषि विस्तार अधिकारी से पुष्टि कर लें।",
        "offline_note": "(इंटरनेट या API कुंजी उपलब्ध न होने के कारण उत्तर अंग्रेज़ी में दिखाया गया है।)",
        "how": "मैंने कैसे तय किया",
    },
    "or": {
        "ask_crop": "କେଉଁ ଫସଲ ପ୍ରଭାବିତ ହୋଇଛି? ମୁଁ ବର୍ତ୍ତମାନ ଏହି ଫସଲଗୁଡ଼ିକ ବିଷୟରେ ଜାଣେ: {crops}।",
        "no_match": "ମୁଁ ଏହାକୁ ମୋର ଜଣାଥିବା କୌଣସି ରୋଗ ସହ ମିଶାଇ ପାରିଲି ନାହିଁ। ଦୟାକରି କହନ୍ତୁ ଗଛର କେଉଁ ଅଂଶ ପ୍ରଭାବିତ, ଦାଗର ରଙ୍ଗ ଓ ଆକାର କିପରି, ଏବଂ ସମ୍ପ୍ରତି ପାଗ କିପରି ଥିଲା?",
        "needs_internet": "ଓଡ଼ିଆ ବୁଝିବା ପାଇଁ ଇଣ୍ଟରନେଟ୍ ଓ API କି ଆବଶ୍ୟକ। ବର୍ତ୍ତମାନ ଦୟାକରି ଇଂରାଜୀରେ ଲେଖନ୍ତୁ।",
        "followup_intro": "ମୁଁ ଏବେ ବି ପୂର୍ଣ୍ଣ ନିଶ୍ଚିତ ନୁହେଁ। ଏହା **{a}** କିମ୍ବା **{b}** ହୋଇପାରେ। ଏହାର ପାର୍ଥକ୍ୟ ଜାଣିବା ପାଇଁ:",
        "followup_outro": "ଦୟାକରି ଆପଣ ଯାହା ଦେଖୁଛନ୍ତି ତାହା ଏକ ବାକ୍ୟରେ ଲେଖନ୍ତୁ।",
        "safety": "କୌଣସି ଔଷଧ ସ୍ପ୍ରେ କରିବା ପୂର୍ବରୁ ଦୟାକରି ଆପଣଙ୍କ ସ୍ଥାନୀୟ କୃଷି ସମ୍ପ୍ରସାରଣ ଅଧିକାରୀଙ୍କ ସହ ଯାଞ୍ଚ କରନ୍ତୁ।",
        "offline_note": "(ଇଣ୍ଟରନେଟ୍ କିମ୍ବା API କି ଉପଲବ୍ଧ ନ ଥିବାରୁ ଉତ୍ତର ଇଂରାଜୀରେ ଦିଆଯାଇଛି।)",
        "how": "ମୁଁ କିପରି ନିଷ୍ପତ୍ତି ନେଲି",
    },
}

# ==========================================
# 2. TEXT PROCESSING & SEARCH ENGINE
# ==========================================
STOP = set("a an the of on in at to and or is are was were it its my our has have had with from by for that this there very some been after then i we you".split())

SYNONYMS = {
    "dot": "spot", "mark": "spot", "blotch": "spot", "speck": "spot", "worm": "caterpillar",
    "rotten": "rot", "burnt": "burn", "withered": "wilt", "droop": "wilt",
    "concentric": "target", "ring": "target", "circle": "target", 
    "circular": "spot", "target-like": "target", "egg-shaped": "oval", "egg": "oval", 
    "seed": "oval", "sesame": "oval"
}

def tokenize(text):
    out = []
    for w in re.findall(r"\b\w+\b", text.lower()):
        if w in STOP: continue
        if w == "leaves": w = "leaf"
        elif len(w) > 4 and (w.endswith("ies") or w.endswith("ied")): w = w[:-3] + "y"
        else:
            for suffix in ("ing", "ed", "es", "s"):
                if len(w) > 4 and w.endswith(suffix):
                    w = w[: -len(suffix)]
                    if len(w) > 3 and w[-1] == w[-2] and w[-1] in "bdgmnprt": w = w[:-1]
                    break
        out.append(SYNONYMS.get(w, w))
    return out

DOCS = (DATA["symptoms"] + " " + DATA["favourable_conditions"]).tolist()
VECTORIZER = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False, ngram_range=(1, 2))
MATRIX = VECTORIZER.fit_transform(DOCS)

def _is_odia(s): return any("\u0b00" <= ch <= "\u0b7f" for ch in s)

def detect_crop(text):
    tokens = [t for t in re.split(r"[\s,;:.!?()\"'।|/\-]+", text.lower()) if t]
    for tok in reversed(tokens):
        for crop in CROPS:
            for alias in ALIASES.get(crop, [crop]):
                if (tok.startswith(alias) if _is_odia(alias) else tok == alias): return crop
                if not _is_odia(alias) and len(alias) > 3 and alias in tok: return crop
    return None

def search_diseases(symptoms, crop=None, top_k=3):
    scores = cosine_similarity(VECTORIZER.transform([symptoms]), MATRIX)[0]
    results = []
    for i, score in enumerate(scores):
        if crop and DATA.loc[i, "crop"].lower() != crop: continue
        results.append((float(score), DATA.loc[i].to_dict()))
    results.sort(key=lambda r: r[0], reverse=True)
    return results[:top_k]

# ==========================================
# 3. GEMINI API (Text, Voice In, Image, Voice Out)
# ==========================================
_CACHE = {}

def _get_working_models(client):
    try:
        available = [m.name.replace("models/", "") for m in client.models.list() if "flash" in m.name.lower()]
        priority = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite", "gemini-3.8-flash", "gemini-2.5-flash"]
        return sorted(available, key=lambda m: priority.index(m) if m in priority else 99)
    except Exception:
        return [GEMINI_MODEL]

def _gemini(prompt, image_file=None):
    key = os.getenv("GEMINI_API_KEY")
    if not key: return None
    try:
        from google import genai
        client = genai.Client(api_key=key)
    except ImportError: return None

    contents = [prompt]
    if image_file:
        contents.append(image_file)

    for model in _get_working_models(client):
        try:
            response = client.models.generate_content(model=model, contents=contents)
            if response.text: return response.text.strip()
        except Exception: pass
    return None

def _transcribe_audio(audio_path, lang):
    key = os.getenv("GEMINI_API_KEY")
    if not key: return None
    try:
        from google import genai
        client = genai.Client(api_key=key)
        audio_file = client.files.upload(file=audio_path)
        
        script_instruction = "in Odia script." if lang == "or" else ("in Hindi script." if lang == "hi" else "in English.")
        prompt = f"Transcribe this audio exactly as spoken. Output {script_instruction} Do NOT translate. Do NOT include filler words. Output ONLY the sentence."
        
        for model in _get_working_models(client):
            try:
                response = client.models.generate_content(model=model, contents=[prompt, audio_file])
                if response.text:
                    try: client.files.delete(name=audio_file.name)
                    except: pass
                    return response.text.strip()
            except Exception: pass
        return None
    except Exception: return None

def _analyze_image(image_path):
    """Uses Gemini Vision to extract symptoms from a leaf photo."""
    key = os.getenv("GEMINI_API_KEY")
    if not key: return None
    try:
        from google import genai
        client = genai.Client(api_key=key)
        image_file = client.files.upload(file=image_path)
        
                # Ask the AI to identify the crop if possible
        prompt = "You are a plant pathologist. Look at this image of a crop plant. Describe the visual symptoms exactly as you see them in English. If you can confidently identify the crop (like tomato, potato, rice), start your response with 'Crop: [Crop Name]'. Then describe the symptoms. Do NOT diagnose."
        
        for model in _get_working_models(client):
            try:
                response = client.models.generate_content(model=model, contents=[prompt, image_file])
                if response.text:
                    try: client.files.delete(name=image_file.name)
                    except: pass
                    return response.text.strip()
            except Exception: pass
        return None
    except Exception as e:
        print(f"Image analysis failed: {e}")
        return None

def _generate_audio(text, lang):
    """Hybrid TTS: Uses local PyTorch for Odia, falls back to cloud for Render."""
    import tempfile
    import os
    import re

    clean_text = text.replace("*", "").replace("#", "").replace(">", "").replace("`", "")
    clean_text = clean_text[:500]

    # 1. Try Local PyTorch Model (Works perfectly on your laptop)
    try:
        import torch
        import scipy.io.wavfile
        from transformers import VitsModel, AutoTokenizer

        if lang == "or":
            model_name = "facebook/mms-tts-ory"
        elif lang == "hi":
            model_name = "facebook/mms-tts-hin"
        else:
            model_name = "facebook/mms-tts-eng"

        model = VitsModel.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        inputs = tokenizer(clean_text, return_tensors="pt")
        with torch.no_grad():
            output = model(**inputs).waveform

        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        temp_path = os.path.abspath(temp_file.name)
        temp_file.close()
        
        scipy.io.wavfile.write(temp_path, rate=model.config.sampling_rate, data=output.numpy().flatten())
        print(f"✓ Local PyTorch MMS-TTS audio generated at: {temp_path}")
        return temp_path
    except ImportError:
        print("ℹ️ PyTorch not found (Render). Falling back to cloud TTS...")
    except Exception as e:
        print(f"❌ Local PyTorch TTS failed: {e}")

    # 2. Fallback to Edge-TTS (Works on Render, sometimes blocked locally)
    try:
        import edge_tts
        import asyncio
        import concurrent.futures

        voice = "or-IN-SubhasiniNeural" if lang == "or" else ("hi-IN-SwaraNeural" if lang == "hi" else "en-IN-NeerjaNeural")

        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        temp_path = os.path.abspath(temp_file.name)
        temp_file.close()

        async def _async_generate():
            communicate = edge_tts.Communicate(clean_text, voice)
            await communicate.save(temp_path)

        try:
            loop = asyncio.get_running_loop()
            with concurrent.futures.ThreadPoolExecutor() as pool:
                pool.submit(asyncio.run, _async_generate()).result()
        except RuntimeError:
            asyncio.run(_async_generate())

        print(f"✓ Edge-TTS audio generated at: {temp_path}")
        return temp_path
    except Exception as e:
        print(f"❌ Edge-TTS failed: {e}")

    # 3. Fallback to gTTS
    try:
        from gtts import gTTS
        tts_lang = "or" if lang == "or" else ("hi" if lang == "hi" else "en")
        tts = gTTS(text=clean_text, lang=tts_lang, slow=False, tld="co.in")
        
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        temp_path = os.path.abspath(temp_file.name)
        temp_file.close()
        
        tts.save(temp_path)
        print(f"✓ gTTS audio generated at: {temp_path}")
        return temp_path
    except Exception as e:
        print(f"❌ gTTS failed: {e}")

    return None

def translate(text, lang, to_english):
    key = (text, lang, to_english)
    if key in _CACHE: return _CACHE[key]
    
    if to_english:
        prompt = f"Translate this message from a farmer describing a sick crop from {LANG_NAME[lang]} into simple English. Output only the translation.\n\nMessage: {text}"
    else:
        prompt = f"Translate into simple {LANG_NAME[lang]} for a farmer. You MUST use the native script. Do NOT use English letters. Keep markdown. Output only the translation.\n\n{text}"
    
    out = _gemini(prompt)
    if out: _CACHE[key] = out
    return out

# ==========================================
# 4. ANSWER WRITERS
# ==========================================
def template_answer(matches, lang="en"):
    _, top = matches[0]
    text = (f"### Most likely: {top['disease']} ({top['crop']})\n"
            f"**What to do now:** {top['organic_cultural_remedy']}.\n\n"
            f"**Prevention:** {top['prevention']}.")
    if lang != "en":
        text += f"\n\n*{UI[lang]['safety']}*"
    return text

def gemini_answer(description, crop, matches, lang="en"):
    records = "\n\n".join(
        f"Record {n}: {m['disease']} (crop: {m['crop']})\nSigns: {m['symptoms']}\nOrganic: {m['organic_cultural_remedy']}\nChemical: {m['chemical_remedy']}\nPrevention: {m['prevention']}"
        for n, (_, m) in enumerate(matches, 1)
    )
    prompt = f"""You are a careful crop-health assistant. Use ONLY the records below.
Never invent chemical names or doses. Write the whole answer in {LANG_NAME[lang]}.
Keep disease names in English in brackets. Answer in under 150 words.
Parts: 1. Most likely cause, 2. Other possibilities, 3. Organic steps first, 4. Prevention.
End with a sentence to confirm with the local agriculture officer.

Crop: {crop}
Description: {description}

{records}"""
    return _gemini(prompt)

# ==========================================
# 5. THE CORE AGENT
# ==========================================
def agent(messages, lang="en"):
    lang = lang if lang in UI else "en"
    ui = UI[lang]
    trace = []

    if lang == "en" and messages:
        latest_msg = messages[-1]
        if any("\u0b00" <= c <= "\u0b7f" for c in latest_msg): lang = "or"; ui = UI[lang]
        elif any("\u0900" <= c <= "\u097f" for c in latest_msg): lang = "hi"; ui = UI[lang]

    if lang != "en":
        translated = [translate(m, lang, to_english=True) for m in messages]
        translated_ok = all(t is not None for t in translated)
        english = [t or m for t, m in zip(translated, messages)]
        trace.append(f"Step 0 - {LANG_NAME[lang]} understood." if translated_ok else "Step 0 - offline.")
    else:
        english, translated_ok = messages, True
    text_en = " ".join(english)

    crop = detect_crop(text_en)
    trace.append(f"Step 1 - crop detected: {crop or 'none'}")
    if not crop:
        names = ", ".join(c if lang == "en" else f"{CROP_LOCAL.get(c, (c, c))[0 if lang == 'hi' else 1]} ({c})" for c in CROPS)
        return ui["ask_crop"].format(crops=names), trace

    search_query = english[-1] if len(english) > 1 else text_en
    matches = search_diseases(search_query, crop)
    trace.append("Step 2 - searched dataset: " + ", ".join(f"{m['disease']} ({s:.2f})" for s, m in matches))

    best = matches[0][0]
    if best < MIN_SCORE:
        trace.append("Step 3 - no match.")
        return (ui["needs_internet"] if (lang != "en" and not translated_ok) else ui["no_match"]), trace

    followups_so_far = len(messages) - 1
    ambiguous = len(matches) > 1 and matches[1][0] > AMBIGUITY * best
    unsure = ambiguous or best < CONFIDENT
    
    if unsure and len(matches) > 1 and followups_so_far < MAX_FOLLOWUPS:
        a, b = matches[0][1], matches[1][1]
        trace.append(f"Step 3 - asking follow-up ({a['disease']} vs {b['disease']})")
        bullets = f"- {a['check_question']}\n- {b['check_question']}"
        if lang != "en": bullets = translate(bullets, lang, to_english=False) or bullets
        return f"{ui['followup_intro'].format(a=a['disease'], b=b['disease'])}\n\n{bullets}\n\n{ui['followup_outro']}", trace

    trace.append("Step 3 - confident, writing answer.")
    answer = gemini_answer(text_en, crop, matches, lang)
    trace.append("Step 4 - answer written by Gemini." if answer else "Step 4 - offline template.")
    return answer or template_answer(matches, lang), trace

# ==========================================
# 6. GRADIO UI
# ==========================================
def build_ui():
    import gradio as gr

    def process_input(message, history, language, text_history):
        lang = LANGS.get(language, "en")
        if text_history is None: text_history = []
        if history is None: history = []

        # 1. Handle Inputs (Text, Audio, Image)
        user_text = ""
        files = []
        if isinstance(message, dict):
            user_text = message.get("text", "")
            files = message.get("files", [])
        else:
            user_text = message

        audio_path = None
        image_path = None
        for f in files:
            if f.endswith(('.wav', '.mp3', '.webm', '.ogg')): audio_path = f
            elif f.endswith(('.jpg', '.jpeg', '.png', '.webp')): image_path = f

        if audio_path:
            user_text = _transcribe_audio(audio_path, lang) or "Could not understand audio."
        elif image_path:
            # 👈 Get the image analysis
            image_analysis = _analyze_image(image_path) or "Could not analyze image."
            # 👈 Combine whatever the user typed with the image analysis
            if user_text.strip():
                user_text = f"{user_text}. Symptoms from image: {image_analysis}"
            else:
                user_text = image_analysis
            
        if not user_text.strip():
            return history, "", None, text_history

        text_history.append(user_text)

        # 2. Call Agent
        reply, trace = agent(text_history, lang)
        steps = "\n".join(f"> {t}  " for t in trace)
        formatted_reply = f"{reply}\n\n---\n> **{UI[lang]['how']}**  \n{steps}"

        # 3. Update Chatbot History (Dictionary Format for new Gradio)
        display_user_msg = user_text
        if image_path:
            display_user_msg = f"📸 [Image Uploaded] Analysis: {user_text}"
            
        history.append({"role": "user", "content": display_user_msg})
        history.append({"role": "assistant", "content": formatted_reply})

        # 4. Generate Voice Output
        audio_output = _generate_audio(reply, lang)

        return history, "", audio_output, text_history

    with gr.Blocks(title="Crop Disease Helper") as demo:
        gr.Markdown("# 🌾 Crop Disease Helper")
        gr.Markdown(f"I know {len(DATA)} problems in {len(CROPS)} crops. Click the mic 🎤 to speak, or upload a photo 📸 of the leaf.")
        
        with gr.Row():
            language = gr.Dropdown(choices=list(LANGS), value="English", label="Language / भाषा / ଭାଷା")
        
        # 👈 Chatbot component (Automatically uses messages format in Gradio 5)
        chatbot = gr.Chatbot(height=500)
        
        with gr.Row():
            chat_input = gr.MultimodalTextbox(
                interactive=True,
                file_count="multiple",
                placeholder="Type a message, record audio, or upload a photo...",
                show_label=False,
                sources=["upload", "microphone"],
                file_types=["audio", "image"]
            )
            
        with gr.Row():
            audio_player = gr.Audio(label="Voice Response (Listen to the advice)", autoplay=True, visible=True)
            clear_btn = gr.Button("Clear Chat 🗑️")

        text_history = gr.State([])

        # Event listeners
        chat_input.submit(
            process_input,
            inputs=[chat_input, chatbot, language, text_history],
            outputs=[chatbot, chat_input, audio_player, text_history]
        )
        
        def clear_all():
            return [], "", None, []

        clear_btn.click(
            clear_all,
            inputs=[],
            outputs=[chatbot, chat_input, audio_player, text_history]
        )

    return demo

if __name__ == "__main__":
    build_ui().launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", 7860)))