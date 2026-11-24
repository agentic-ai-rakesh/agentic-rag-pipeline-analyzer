"""
Generate the sample products, save them to products.json, and load them into MongoDB.

    P001-P100   the first catalog (CATALOG): 5 categories x 5 product types, 20% of each
                category out of stock
    P101-P200   100 more (MORE_CATALOG): 5 new product types per category, 4 products
                each, all in stock with quantities from 5 to 250

Usage:
    python seed_products.py              # write products.json and load into MongoDB (200)
    python seed_products.py --json-only  # only write products.json
    python seed_products.py --more 0     # only the first 100

MongoDB settings come from the RAG project's .env (one folder up):
    MONGO_URI, MONGO_DB (default product_search), MONGO_COLLECTION (default products)

Loading replaces the collection's documents, so running it again is safe.
"""

import argparse
import json
import os
import random
from pathlib import Path


from utils.mongo import get_database  # noqa: E402  (loads the repo's .env)

BASE_DIR = Path(__file__).resolve().parent
JSON_PATH = BASE_DIR / "products.json"
# Settings are shared with the RAG pipeline: one .env at the repo root (utils.config).

# Fixed seed so every run creates the same catalog and searches are repeatable.
SEED = 42
# Share of each category's products that are out of stock (stock = 0).
OUT_OF_STOCK_SHARE = 0.20

# Each category has its own brands and items, so a product's brand, category and
# description always fit together (no "Bestseller Novel" in Sports).
CATALOG = {
    "Electronics": {
        "brands": ["TechNova", "SoundPeak", "VoltEdge"],
        "items": {
            "Headphones": (40, 350, ["Active noise cancelling", "30-hour battery life",
                                     "Bluetooth 5.3 connection", "Foldable design"]),
            "Smartwatch": (80, 450, ["Heart-rate and sleep tracking", "Water resistant to 50 m",
                                     "7-day battery life", "GPS for runs and rides"]),
            "Bluetooth Speaker": (25, 250, ["360-degree sound", "IPX7 waterproof",
                                            "12-hour playtime", "Pairs two speakers for stereo"]),
            "Wireless Earbuds": (30, 280, ["Touch controls", "Charging case with USB-C",
                                           "Low-latency gaming mode", "Sweat resistant"]),
            "Power Bank": (15, 90, ["20000 mAh capacity", "Fast charging 65 W",
                                    "Charges a laptop", "Airline-safe size"]),
        },
        "adjectives": ["Wireless", "Smart", "Compact", "Premium", "Pro"],
    },
    "Clothing": {
        "brands": ["UrbanFit", "Northline", "ThreadCo"],
        "items": {
            "Running Shoes": (45, 220, ["Breathable mesh upper", "Cushioned midsole",
                                        "Non-slip rubber outsole", "Lightweight for long runs"]),
            "Rain Jacket": (50, 260, ["Waterproof and windproof", "Packs into its own pocket",
                                      "Adjustable hood", "Taped seams"]),
            "Hoodie": (25, 120, ["Soft cotton fleece", "Kangaroo pocket",
                                 "Relaxed fit", "Machine washable"]),
            "Denim Jeans": (30, 150, ["Stretch denim", "Slim fit",
                                      "Five-pocket styling", "Fade resistant"]),
            "Wool Socks": (10, 35, ["Merino wool blend", "Cushioned sole",
                                    "Keeps feet warm and dry", "Pack of 3 pairs"]),
        },
        "adjectives": ["Classic", "Lightweight", "Eco-Friendly", "Durable", "Everyday"],
    },
    "Home & Kitchen": {
        "brands": ["HomeEssentials", "BrewMaster", "KitchenCraft"],
        "items": {
            "Coffee Maker": (30, 400, ["Brews 12 cups", "Programmable timer",
                                       "Keep-warm plate", "Reusable filter"]),
            "Blender": (35, 300, ["1000 W motor", "Crushes ice", "BPA-free jug",
                                  "Six speed settings"]),
            "Air Fryer": (50, 250, ["5-litre basket", "Cooks with little or no oil",
                                    "Digital presets", "Dishwasher-safe parts"]),
            "Non-Stick Pan": (15, 120, ["PFOA-free coating", "Works on induction",
                                        "Oven safe to 200 C", "Cool-touch handle"]),
            "Electric Kettle": (20, 110, ["Boils 1.7 litres in minutes", "Auto shut-off",
                                          "Temperature control", "Stainless steel body"]),
        },
        "adjectives": ["Compact", "Stainless", "Smart", "Family-Size", "Premium"],
    },
    "Sports": {
        "brands": ["PeakPerformance", "IronCore", "TrailBlaze"],
        "items": {
            "Yoga Mat": (15, 90, ["6 mm thick cushioning", "Non-slip surface",
                                  "Carry strap included", "Easy to clean"]),
            "Dumbbell Set": (40, 350, ["Adjustable weights", "Anti-roll hex heads",
                                       "Knurled steel handles", "Storage rack included"]),
            "Hiking Backpack": (40, 220, ["35-litre capacity", "Rain cover included",
                                          "Padded hip belt", "Hydration sleeve"]),
            "Resistance Bands": (10, 45, ["Five resistance levels", "Door anchor included",
                                          "Latex-free", "Travel pouch"]),
            "Cycling Helmet": (35, 200, ["Lightweight shell", "Adjustable fit dial",
                                         "Ventilation channels", "Rear safety light"]),
        },
        "adjectives": ["Ergonomic", "Durable", "Lightweight", "Pro", "Eco-Friendly"],
    },
    "Books": {
        "brands": ["ReadWell", "PageTurner", "Inkwell Press"],
        "items": {
            "Bestseller Novel": (8, 30, ["Award-winning author", "Gripping plot",
                                         "Paperback edition", "Book club favourite"]),
            "Cookbook": (15, 45, ["Over 100 recipes", "Step-by-step photos",
                                  "Vegetarian options", "Quick weeknight meals"]),
            "Python Programming Guide": (25, 70, ["Beginner to advanced", "Hands-on projects",
                                                  "Covers data science basics", "Code examples online"]),
            "Travel Guide": (12, 35, ["Maps and itineraries", "Budget tips",
                                      "Local food recommendations", "Updated this year"]),
            "Children's Picture Book": (6, 25, ["Colourful illustrations", "Ages 3 to 6",
                                                "Hardcover", "Read-aloud story"]),
        },
        "adjectives": ["Illustrated", "Bestselling", "Deluxe", "Pocket", "Collector's"],
    },
}


# 100 more products for the same categories: five new product types in each.
MORE_CATALOG = {
    "Electronics": {
        "Wireless Mouse": (15, 90, ["Silent clicks", "Ergonomic shape", "Works on glass",
                                    "Up to 12 months battery"]),
        "Mechanical Keyboard": (45, 220, ["Hot-swappable switches", "RGB backlight",
                                          "Aluminium frame", "USB-C and Bluetooth"]),
        "Webcam": (30, 180, ["1080p at 60 fps", "Built-in privacy shutter",
                             "Dual noise-cancelling mics", "Auto light correction"]),
        "Portable SSD": (50, 260, ["1 TB storage", "Up to 1050 MB/s", "Drop resistant",
                                   "Works with phones and laptops"]),
        "Laptop Bag": (25, 140, ["Fits 15.6-inch laptops", "Water-resistant fabric",
                                 "Padded laptop sleeve", "Luggage strap"]),
    },
    "Clothing": {
        "Winter Jacket": (80, 320, ["Insulated down fill", "Water-repellent shell",
                                    "Detachable hood", "Rated to -20 C"]),
        "Cotton T-Shirt": (10, 45, ["100% organic cotton", "Crew neck", "Pre-shrunk",
                                    "Available in 8 colours"]),
        "Yoga Leggings": (20, 90, ["Four-way stretch", "High waist", "Squat-proof fabric",
                                   "Hidden pocket"]),
        "Baseball Cap": (12, 40, ["Adjustable strap", "Breathable cotton twill",
                                  "Curved brim", "Embroidered logo"]),
        "Hiking Boots": (70, 260, ["Waterproof leather", "Ankle support", "Vibram outsole",
                                   "Breathable lining"]),
    },
    "Home & Kitchen": {
        "Toaster": (25, 150, ["Four extra-wide slots", "Seven browning levels",
                              "Defrost and reheat", "Removable crumb tray"]),
        "Chef Knife Set": (35, 280, ["German stainless steel", "Six knives with block",
                                     "Full-tang handles", "Sharpener included"]),
        "Rice Cooker": (30, 180, ["Cooks up to 10 cups", "Keep-warm mode",
                                  "Steaming basket", "Non-stick inner pot"]),
        "Food Storage Set": (15, 60, ["20 airtight containers", "BPA-free",
                                      "Microwave and freezer safe", "Stackable lids"]),
        "Insulated Water Bottle": (12, 50, ["Keeps drinks cold 24 h, hot 12 h",
                                            "Leak-proof lid", "750 ml", "Stainless steel"]),
    },
    "Sports": {
        "Football": (15, 70, ["Size 5 match ball", "Machine-stitched panels",
                              "Water-resistant cover", "Holds air for weeks"]),
        "Tennis Racket": (40, 240, ["Graphite frame", "Pre-strung", "Oversized head",
                                    "Cover included"]),
        "Jump Rope": (8, 35, ["Adjustable length", "Ball-bearing handles",
                              "Tangle-free cable", "Counts your jumps"]),
        "Foam Roller": (15, 60, ["High-density foam", "Textured surface",
                                 "Eases muscle soreness", "45 cm long"]),
        "Swimming Goggles": (10, 45, ["Anti-fog lenses", "UV protection",
                                      "Adjustable nose bridge", "Leak-proof seal"]),
    },
    "Books": {
        "Science Fiction Novel": (9, 30, ["Epic space adventure", "Award-nominated",
                                          "First in a trilogy", "Paperback edition"]),
        "Mystery Thriller": (8, 28, ["Twist ending", "Detective series",
                                     "Fast-paced chapters", "Paperback edition"]),
        "History Book": (15, 50, ["Covers 2,000 years", "Maps and timelines",
                                  "Written by a historian", "Hardcover"]),
        "Self-Help Book": (10, 32, ["Practical daily habits", "Exercises in every chapter",
                                    "Bestselling author", "Paperback edition"]),
        "Photography Guide": (18, 55, ["Camera settings explained", "Composition tips",
                                       "Phone and DSLR", "Full-colour photos"]),
    },
}
MORE_PER_TYPE = 4


def generate_more(start=101, per_type=MORE_PER_TYPE, used_titles=None, seed=SEED):
    """
    MORE_CATALOG's products, numbered from `start`: `per_type` of each new product type,
    with the category's brands and adjectives, all in stock (5 to 250 units).
    """
    rng = random.Random(f"{seed}-more")
    used_titles = set(used_titles or ())
    products = []
    for category, items in MORE_CATALOG.items():
        spec = CATALOG[category]
        for item, (low, high, features) in items.items():
            for _ in range(per_type):
                brand = rng.choice(spec["brands"])
                # Skip adjectives already in the name ("Wireless Wireless Mouse").
                adjectives = [a for a in spec["adjectives"] if a.lower() not in item.lower()]
                for adjective in rng.sample(adjectives, len(adjectives)):
                    title = f"{brand} {adjective} {item}"
                    if title not in used_titles:
                        break
                else:
                    title = f"{brand} {rng.choice(adjectives)} {item} {rng.randint(2, 9)}"
                used_titles.add(title)
                products.append({
                    "product_id": f"P{start + len(products):03d}",
                    "title": title, "brand": brand, "category": category, "item_type": item,
                    "price": round(rng.uniform(low, high), 2), "currency": "USD",
                    "rating": round(rng.uniform(3.0, 5.0), 1),
                    "stock": rng.randint(5, 250),
                    "bullets": rng.sample(features, 3) + [
                        f"Made by {brand}.",
                        rng.choice(["1-year warranty.", "2-year warranty.", "30-day returns."]),
                    ],
                    "tags": sorted({category.lower(), item.lower(), brand.lower()}),
                })
    return products


def generate_products(count=100, seed=SEED):
    """Spread `count` products evenly over the categories and their items."""
    rng = random.Random(seed)
    combos = [
        (category, item)
        for category, spec in CATALOG.items()
        for item in spec["items"]
    ]
    products, used_titles = [], set()
    for i in range(count):
        category, item = combos[i % len(combos)]
        spec = CATALOG[category]
        low, high, features = spec["items"][item]
        brand = rng.choice(spec["brands"])
        # Avoid duplicate titles: try other adjectives, then add a model number.
        for adjective in rng.sample(spec["adjectives"], len(spec["adjectives"])):
            title = f"{brand} {adjective} {item}"
            if title not in used_titles:
                break
        else:
            title = f"{brand} {rng.choice(spec['adjectives'])} {item} {rng.randint(2, 9)}"
        used_titles.add(title)

        products.append({
            "product_id": f"P{i + 1:03d}",
            "title": title,
            "brand": brand,
            "category": category,
            "item_type": item,
            "price": round(rng.uniform(low, high), 2),
            "currency": "USD",
            "rating": round(rng.uniform(3.0, 5.0), 1),
            "stock": rng.randint(0, 200),
            "bullets": rng.sample(features, 3) + [
                f"Made by {brand}.",
                rng.choice(["1-year warranty.", "2-year warranty.", "30-day returns."]),
            ],
            "tags": sorted({category.lower(), item.lower(), brand.lower()}),
        })
    mark_out_of_stock(products, OUT_OF_STOCK_SHARE, seed)
    return products


def mark_out_of_stock(products, share, seed=SEED):
    """
    Set stock to 0 for `share` of the products in every category, picked at
    random; every other product keeps at least 1 in stock. A separate random
    generator is used so titles and prices stay the same as before.
    """
    rng = random.Random(f"{seed}-stock")
    by_category = {}
    for product in products:
        by_category.setdefault(product["category"], []).append(product)
    for items in by_category.values():
        empty = {id(p) for p in rng.sample(items, round(len(items) * share))}
        for product in items:
            product["stock"] = 0 if id(product) in empty else max(product["stock"], 1)


def get_collection():
    """
    Return the products collection named by MONGO_URI / MONGO_DB / MONGO_COLLECTION.
    Raises MongoNotConfigured (a RuntimeError) when pymongo or MONGO_URI is missing.
    """
    db = get_database(os.getenv("MONGO_DB", "product_search"))
    return db[os.getenv("MONGO_COLLECTION", "products")]


def load_into_mongo(products):
    from pymongo import ASCENDING, TEXT

    collection = get_collection()
    collection.delete_many({})
    # insert_many adds _id to each dict; insert copies so products.json stays clean.
    collection.insert_many([dict(product) for product in products])
    collection.create_index([("product_id", ASCENDING)], unique=True)
    collection.create_index([("price", ASCENDING)])
    collection.create_index([("category", ASCENDING), ("price", ASCENDING)])
    collection.create_index([("title", TEXT), ("bullets", TEXT), ("tags", TEXT)],
                            name="product_text")
    return collection


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--count", type=int, default=100, help="Products in the first catalog")
    parser.add_argument("--more", type=int, default=MORE_PER_TYPE,
                        help="Products per new product type (MORE_CATALOG); 0 for none")
    parser.add_argument("--json-only", action="store_true", help="Skip loading into MongoDB")
    args = parser.parse_args()

    products = generate_products(args.count)
    if args.more:
        products += generate_more(start=len(products) + 1, per_type=args.more,
                                  used_titles={p["title"] for p in products})
    JSON_PATH.write_text(json.dumps(products, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(products)} products to {JSON_PATH}")

    if not args.json_only:
        try:
            collection = load_into_mongo(products)
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        print(f"Loaded {collection.count_documents({})} products into "
              f"{collection.database.name}.{collection.name}")


if __name__ == "__main__":
    main()
