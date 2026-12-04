"""Generate a synthetic sample dataset of genuine and fake product reviews.

Real-world benchmark: Amazon / Yelp fake-review datasets (e.g. the Kaggle
"Fake Reviews Dataset" with computer-generated CG vs original OR reviews).
This script makes a small stand-in so the project runs without downloads.

Run:  python -m src.generate_sample_data
"""
import random
import pandas as pd

from src.config import DATA_PATH

random.seed(11)

CATS = {
    "Headphones": ["battery life", "sound quality", "fit", "bluetooth range", "noise cancelling"],
    "Blender": ["motor", "lid", "jar size", "noise level", "cleaning"],
    "Backpack": ["zippers", "padding", "laptop pocket", "straps", "water resistance"],
    "Running Shoes": ["cushioning", "grip", "sizing", "breathability", "arch support"],
    "Coffee Maker": ["brew time", "carafe", "water tank", "temperature", "timer"],
    "Phone Case": ["grip", "buttons", "drop protection", "charging port cutout", "thickness"],
    "Yoga Mat": ["thickness", "grip", "smell", "length", "cushion"],
    "Desk Lamp": ["brightness", "stand", "touch controls", "colour modes", "cable length"],
    "Water Bottle": ["insulation", "cap", "leak proofing", "weight", "lid seal"],
    "Bluetooth Speaker": ["bass", "battery", "pairing", "waterproofing", "volume"],
}
GOOD = ["really good", "better than I expected", "solid", "very decent", "nicely done"]
OK = ["fine but nothing special", "average", "okay for the price", "a bit disappointing"]
CTX = ["I have been using this for {n} {u} now.", "Bought this for my {w} and we use it most days.",
       "Picked this up after my old one broke.", "Ordered this two weeks ago and tested it properly."]
CON = ["The {a} could be better.", "Wish the {a} was improved.", "A little pricey for what you get.",
       "The {a} started to feel loose after a month.", "Took a while to get used to the {a}."]
VERD = ["Overall decent value and I would buy again.", "Good for the price, not perfect.",
        "Does the job. Would recommend if it is on sale.", "Happy enough, though I would not call it amazing."]
GEN_SHORT = ["Works as described, arrived on time.", "Good product, does what it says.",
             "Love it, works great and fast delivery.", "Nice quality for the price.",
             "Happy with this purchase, would buy again.", "Great value, no complaints so far."]
FAKE_POS = [
    "BEST {c} EVER!!! Highly recommend to everyone! Five stars! Amazing quality and great seller. Must buy now!!!",
    "Absolutely perfect product, exceeded all my expectations. Buy it you will not regret. A+++ seller, fast shipping!",
    "I received this product at a discount in exchange for my honest review. It is perfect and amazing, five stars!",
    "Wow wow wow! Incredible {c}, life changing! Everyone needs this. Best purchase of my life, 100 percent recommended!!!",
    "Excellent excellent excellent. Top quality, perfect in every way. Visit www.dealzone.com and use code SAVE20 for a discount!",
    "Amazing amazing product. Super fast delivery, fantastic seller, will buy again and again. Highly highly recommended!!",
    "This {c} is the best on the market, nothing compares. Perfect, flawless, worth every penny. Do not miss out!!!",
]
FAKE_NEG = [
    "TERRIBLE product, do not buy! Total waste of money. Broke immediately. Buy the competitor brand instead!!!",
    "Worst {c} ever, complete scam. Seller is a fraud, do not trust this company!!! One star is too much.",
    "Horrible horrible horrible. Fake product, cheap plastic, will explode. AVOID AT ALL COSTS!!!",
    "Never buy this! Useless garbage, stopped working in a day. Another brand is much better, check their website.",
]
HARD_FAKE = [
    "I have used this {c} for a few weeks and the {a} is amazing. No issues at all, perfect, would recommend to anyone. Five stars.",
    "Great {c}, the {a} is excellent and the quality is outstanding. Fast delivery and great price, very satisfied customer.",
]
COMPS = ["Brand X", "AcmeCo", "ZetaTech"]


def genuine():
    cat = random.choice(list(CATS)); a = random.sample(CATS[cat], 2)
    r = random.choices([1, 2, 3, 4, 5], [6, 9, 17, 36, 32])[0]
    ctx = random.choice(CTX).format(n=random.randint(2, 18), u=random.choice(["days", "weeks", "months"]),
                                    w=random.choice(["wife", "son", "dad", "roommate", "team"]))
    tone = GOOD if r >= 4 else OK
    body = f"{ctx} The {a[0]} is {random.choice(tone)}. {random.choice(CON).format(a=a[1])} {random.choice(VERD)}"
    title = random.choice(["Decent " + cat, "Solid for the price", "Mixed feelings", "Good but not perfect", "Does the job", cat + " review"])
    return dict(product_category=cat, rating=r, review_title=title, review_text=body,
                verified_purchase=int(random.random() < 0.88), helpful_votes=random.choice([0, 0, 1, 2, 3, 5, 8, 12]), is_fake=0)


def genuine_short():
    cat = random.choice(list(CATS))
    return dict(product_category=cat, rating=random.choice([4, 5, 5]), review_title=random.choice(["Good", "Great product", "Happy"]),
                review_text=random.choice(GEN_SHORT), verified_purchase=int(random.random() < 0.9),
                helpful_votes=random.choice([0, 0, 1, 2]), is_fake=0)


def fake():
    cat = random.choice(list(CATS))
    neg = random.random() < 0.25
    txt = random.choice(FAKE_NEG if neg else FAKE_POS).format(c=cat.lower())
    return dict(product_category=cat, rating=1 if neg else random.choices([5, 4], [85, 15])[0],
                review_title=random.choice(["BEST EVER!!!", "Amazing!!!", "Perfect", "5 STARS", "Must buy"] if not neg
                                           else ["SCAM!!!", "Terrible", "DO NOT BUY", "Worst ever"]),
                review_text=txt, verified_purchase=int(random.random() < 0.3),
                helpful_votes=random.choice([0, 0, 0, 0, 1]), is_fake=1)


def hard_fake():
    cat = random.choice(list(CATS)); a = random.choice(CATS[cat])
    return dict(product_category=cat, rating=5, review_title=random.choice(["Great " + cat, "Excellent", "Very satisfied"]),
                review_text=random.choice(HARD_FAKE).format(c=cat.lower(), a=a),
                verified_purchase=int(random.random() < 0.55), helpful_votes=random.choice([0, 0, 1, 2]), is_fake=1)


def genuine_excited():
    """Real customers sometimes write short, excited, unverified reviews too."""
    cat = random.choice(list(CATS))
    return dict(product_category=cat, rating=5, review_title=random.choice(["Love it!!!", "AMAZING", "Great buy!!!"]),
                review_text=random.choice(["I LOVE this " + cat.lower() + "!!! Highly recommend, works great!!!",
                                           "Amazing " + cat.lower() + ", perfect for me! Fast delivery, would buy again!!!"]),
                verified_purchase=int(random.random() < 0.6), helpful_votes=random.choice([0, 1, 2, 4]), is_fake=0)


def fake_mimic():
    """Paid reviewers copy a genuine, balanced style to avoid detection."""
    row = genuine()
    row.update(is_fake=1, verified_purchase=int(random.random() < 0.7), helpful_votes=random.choice([0, 0, 1, 3]))
    return row


def generate(n_gen=700, n_fake=300, n_hard_gen=90, n_hard_fake=70, n_excited=45, n_mimic=40):
    rows = [genuine() for _ in range(n_gen)] + [fake() for _ in range(n_fake)] \
         + [genuine_short() for _ in range(n_hard_gen)] + [hard_fake() for _ in range(n_hard_fake)] \
         + [genuine_excited() for _ in range(n_excited)] + [fake_mimic() for _ in range(n_mimic)]
    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    df.insert(0, "review_id", range(1, len(df) + 1))
    return df


if __name__ == "__main__":
    d = generate()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(d)} rows to {DATA_PATH}")
    print(d["is_fake"].value_counts().rename({0: "genuine", 1: "fake"}))
