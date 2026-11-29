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

from app import AMBIGUITY, CONFIDENT, search_diseases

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
    # --- new crops and diseases (v2) ---
    ("rice", "leaves turning orange from the tip and plants are short with small panicles and green hoppers around", "Tungro"),
    ("rice", "some grains became big green velvety balls in the panicle", "False smut"),
    ("rice", "the middle shoot dried and comes out when pulled and the ear heads are white and empty", "Yellow stem borer"),
    ("rice", "round patches of the field dried like burnt and many small brown insects near the water", "Brown planthopper"),
    ("rice", "rusty brown streaks on middle leaves of young plants and growth is patchy in the field", "Zinc deficiency (Khaira)"),
    ("tomato", "caterpillar holes in the fruit and the fruit rots and falls", "Fruit borer"),
    ("tomato", "bottom of the green fruit has a black leathery sunken spot but the leaves are fine", "Blossom end rot"),
    ("wheat", "orange yellow powder stripes along the leaf that stain my fingers", "Yellow rust"),
    ("wheat", "scattered round orange brown dots on the leaf that rub off as rust powder", "Brown rust (leaf rust)"),
    ("wheat", "ears came out black like soot with no grains", "Loose smut"),
    ("maize", "long tan cigar shaped patches on the lower leaves that burn the leaf", "Northern leaf blight"),
    ("maize", "leaves have many holes and there is sawdust like dirt in the centre of the plant", "Fall armyworm"),
    ("maize", "brick red powdery bumps on both sides of the leaf", "Common rust"),
    ("brinjal", "tender shoots drooped and dried and the fruits have holes with dirt", "Shoot and fruit borer"),
    ("brinjal", "plant wilted suddenly while still green and the stem water looks milky", "Bacterial wilt"),
    ("brinjal", "leaves tiny and narrow and the plant is bushy and there are no brinjals", "Little leaf"),
    ("chilli", "ripe chillies have sunken dark spots with black dots in rings and they shrivel", "Anthracnose (fruit rot)"),
    ("chilli", "leaves curled and crinkled and small and tiny insects under the leaf and flowers falling", "Leaf curl complex"),
    ("chilli", "small seedlings in the nursery fell over and rotted at the soil level", "Damping off"),
    ("okra", "leaf veins turned yellow like a net while the leaf is green and whiteflies are many", "Yellow vein mosaic"),
    ("okra", "white flour like powder on top of the leaves", "Powdery mildew"),
    ("groundnut", "round dark spots with yellow ring on leaves and the leaves are falling early", "Tikka leaf spot"),
    ("groundnut", "young plants collapsed suddenly and the base is covered in black soot like mould", "Collar rot"),
    ("cotton", "leaves curled upward with thick veins and small outgrowths below and many whiteflies", "Leaf curl virus"),
    ("cotton", "twisted flowers that never open and pink worms inside the bolls", "Pink bollworm"),
    ("sugarcane", "top leaves drying and the inside of the cane is red with white bands and smells sour", "Red rot"),
    ("sugarcane", "black whip like shoot with black powder coming from the top of the cane", "Smut"),
    ("banana", "old leaves yellow and hanging around the stem and the inside of the stem is brown", "Panama wilt"),
    ("banana", "brown spots with grey centre on leaves and the leaves are drying from the edges", "Sigatoka leaf spot"),
    ("mango", "white powder on flower stalks and the tiny fruits are dropping", "Powdery mildew"),
    ("mango", "black sunken spots on fruits after rains and black spots on flower stalks", "Anthracnose"),
    ("onion", "purple brown patches on leaves with yellow edges and the flower stalks broke", "Purple blotch"),
    ("onion", "plants pull out easily with rotten roots and white rot at the bulb bottom", "Basal rot"),
]

VAGUE = [
    ("tomato", "plant looks unhealthy", "__ask__"),
    ("rice", "field is not growing properly", "__ask__"),
    ("potato", "leaves are yellow", "__ask__"),
    ("maize", "plant seems weak", "__ask__"),
    ("wheat", "crop is turning yellow", "__ask__"),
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


def behaviour():
    """What would the AGENT do? Answer correctly, ask a follow-up question, or answer confidently but wrongly?"""
    right = asked = wrong = 0
    for crop, text, truth in TESTS:
        res = search_diseases(text, crop, top_k=3)
        best = res[0][0]
        unsure = best < CONFIDENT or (len(res) > 1 and res[1][0] > AMBIGUITY * best)
        correct = (res[0][1]["crop"].lower(), res[0][1]["disease"]) == (crop, truth)
        if unsure:
            asked += 1
        elif correct:
            right += 1
        else:
            wrong += 1
    n = len(TESTS)
    return 100 * right / n, 100 * asked / n, 100 * wrong / n


if __name__ == "__main__":
    t1_crop, t3_crop, misses = run(True)
    t1_none, t3_none, _ = run(False)

    print(f"Test cases: {len(TESTS)}")
    print(f"WITH crop given    -> top-1: {t1_crop:.0f}%   top-3: {t3_crop:.0f}%")
    print(f"WITHOUT crop given -> top-1: {t1_none:.0f}%   top-3: {t3_none:.0f}%")
    right, asked, wrong = behaviour()
    print(f"\nAGENT BEHAVIOUR (crop given): answered correctly {right:.0f}% | asked a follow-up {asked:.0f}% | confidently wrong {wrong:.0f}%")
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
