"""
This is your EXPERIMENT. It tests the agent's search tool on cases it has not memorised
and measures accuracy, with and without telling the agent which crop it is.

Run:  python evaluate.py      (creates accuracy.png for your poster)

IMPORTANT for honest science: write test descriptions in your OWN words, or ask friends,
a teacher or a farmer to describe photos. Do not copy sentences from disease_data.csv,
or the test is too easy and the result is meaningless.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from app import search_diseases

# (crop, description in everyday words, correct disease)
TESTS = [
    ("rice", "diamond shaped spots on the leaves with grey middle and the neck of the panicle broke", "Blast"),
    ("rice", "white empty panicles and the neck turned black after cool humid nights", "Blast"),
    ("rice", "yellow stripes from the leaf tip with wavy edges and milky drops in the morning", "Bacterial leaf blight"),
    ("rice", "seedlings are wilting and leaves look scorched after heavy rain and wind", "Bacterial leaf blight"),
    ("rice", "tiny oval brown spots like sesame seeds with yellow ring and the soil is poor", "Brown spot"),
    ("rice", "grey green oval patches at the base of the plant just above the water spreading upward and the crop is very dense", "Sheath blight"),
    ("tomato", "brown spots with rings like a target on the old leaves at the bottom", "Early blight"),
    ("tomato", "lower leaves have dark spots with yellow around them and they dry up and fall", "Early blight"),
    ("tomato", "dark oily patches on leaves after foggy wet days and white fluff under the leaf", "Late blight"),
    ("tomato", "fruit has firm brown patches and stems turned black quickly in the rain", "Late blight"),
    ("tomato", "leaves curled upward thick and small and lots of tiny white insects under them", "Leaf curl virus"),
    ("tomato", "plant is stunted and bushy with yellow edges on curled leaves and no fruits", "Leaf curl virus"),
    ("tomato", "whole plant suddenly wilted but leaves still green and the stem gives milky threads in water", "Bacterial wilt"),
    ("tomato", "plants wilt in the afternoon and recover at night then die and the inside of the stem is brown", "Bacterial wilt"),
    ("potato", "target like rings on old leaves and dark sunken spots on the tubers", "Early blight"),
    ("potato", "water soaked dark patches spreading fast with white fuzz underneath and tubers rotten reddish brown inside", "Late blight"),
    ("potato", "black hard specks stuck on the tuber skin that will not wash off", "Black scurf"),
    ("potato", "tuber skin is rough and corky with scabs but the plant looks healthy", "Common scab"),
    # --- harder cases: messy, farmer-style wording ---
    ("rice", "leaves are burning from the tips and drying up after the storm", "Bacterial leaf blight"),
    ("rice", "grain heads came out empty and white", "Blast"),
    ("rice", "lots of small brown dots on leaves and the land is not fertile", "Brown spot"),
    ("tomato", "lower leaves have round dark marks and are falling", "Early blight"),
    ("tomato", "plant died in one week after continuous rain with leaves black and slimy", "Late blight"),
    ("tomato", "new leaves are crumpled and small and the plant is not growing with whiteflies everywhere", "Leaf curl virus"),
    ("tomato", "healthy looking plant dropped suddenly in the afternoon sun", "Bacterial wilt"),
    ("potato", "brown marks on leaves and rotten potatoes", "Late blight"),
    ("potato", "potatoes have black dirt-like patches stuck on the skin", "Black scurf"),
    ("potato", "rough skin on potatoes", "Common scab"),
]


def run(use_crop):
    top1 = top3 = 0
    misses = []
    for crop, text, truth in TESTS:
        results = search_diseases(text, crop if use_crop else None, top_k=3)
        ranked = [(m["crop"].lower(), m["disease"]) for _, m in results]
        if ranked[0] == (crop, truth):
            top1 += 1
        else:
            misses.append((crop, truth, ranked[0][1], text))
        if (crop, truth) in ranked:
            top3 += 1
    n = len(TESTS)
    return 100 * top1 / n, 100 * top3 / n, misses


if __name__ == "__main__":
    t1_crop, t3_crop, misses = run(True)
    t1_none, t3_none, _ = run(False)

    print(f"Test cases: {len(TESTS)}")
    print(f"WITH crop given    -> top-1: {t1_crop:.0f}%   top-3: {t3_crop:.0f}%")
    print(f"WITHOUT crop given -> top-1: {t1_none:.0f}%   top-3: {t3_none:.0f}%")
    print("\nWrong top-1 answers (with crop given). Study these, they are your error analysis:")
    for crop, truth, got, text in misses:
        print(f"  [{crop}] expected '{truth}' but got '{got}'\n      description: {text}")

    labels = ["Top-1 accuracy", "Top-3 accuracy"]
    x = range(2)
    w = 0.35
    plt.figure(figsize=(6, 4))
    plt.bar([i - w / 2 for i in x], [t1_crop, t3_crop], w, label="Crop given")
    plt.bar([i + w / 2 for i in x], [t1_none, t3_none], w, label="Crop not given")
    plt.xticks(list(x), labels)
    plt.ylabel("% of test cases correct")
    plt.ylim(0, 105)
    plt.title("Crop Disease Helper: search accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig("accuracy.png", dpi=150)
    print("\nSaved chart: accuracy.png")
