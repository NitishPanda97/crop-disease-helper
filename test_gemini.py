import os
from app import translate, detect_crop, search_diseases

print("API key set:", bool(os.getenv("GEMINI_API_KEY")))
print("Model:", os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
print("---")

test = "ମୋ ଧାନ ପତ୍ରରେ ଧୂସର ମଝି ଥିବା ବାଦାମୀ ଦାଗ ଦେଖାଯାଉଛି"
print("Original (Odia):", test)

out = translate(test, "or", to_english=True)
print("Translated → English:", out)

if out:
    crop = detect_crop(test + " " + out)
    print("Detected crop:", crop)
    for score, rec in search_diseases(out, crop, top_k=3):
        print(f"  {rec['disease']}: {score:.3f}")