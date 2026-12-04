from pathlib import Path

RAG_DOCS_DIR = Path(__file__).resolve().parent / "rag_docs"
RAG_DOCS_DIR.mkdir(parents=True, exist_ok=True)

CROP_GUIDES = {
    "rice_advisory.txt": """Crop: Rice (Paddy) - Telangana Agronomic & Leaf Disease Guide
Model Routing: rice (best_RiceDisease_Clean.pt)

1. Rice Brown Spot (Bipolaris oryzae)
- Symptoms: Oval or circular dark brown spots with yellow halos on paddy leaves; severe cases cause leaf drying and poor grain filling.
- Immediate Action: Stop nitrogen (urea) top-dressing immediately and drain excess stagnant water from the field.
- Nutrient Correction: Brown Spot is closely linked to potassium (K) and zinc deficiency. Apply Muriate of Potash (MOP) during the vegetative or tillering stage and Zinc Sulphate (20 kg/acre) if deficient.
- Chemical Control: Spray Mancozeb 75% WP (2.5 g/liter of water) or Propiconazole 25% EC (1 ml/liter) or Tricyclazole 75% WP (0.6 g/liter) at early symptom appearance; repeat after 10 to 14 days if needed.
- Prevention: Use certified disease-free seeds treated with Pseudomonas fluorescens (10 g/kg seed) or Carbendazim + Mancozeb (2 g/kg seed), and destroy infected stubble after harvest.

2. Rice Bacterial Leaf Blight (Xanthomonas oryzae)
- Symptoms: Water-soaked yellow-orange stripes starting from leaf tips and margins, turning wavy and straw-colored.
- Immediate Action: Drain standing water completely and halt all nitrogen fertilizer applications.
- Nutrient & Water Management: Apply balanced Potash (MOP) to strengthen plant cell walls and maintain shallow, well-aerated irrigation.
- Targeted Control: Fungicides are ineffective against bacterial blight. Spray Copper Hydroxide 77% WP (2 g/liter) or Copper Oxychloride 50% WP (2.5 g/liter) on early-infected patches as advised by local PJTAU extension officers.
- Prevention: Avoid clipping seedling tips during transplanting and keep field bunds free of weed hosts.

3. Rice Leaf Blast (Pyricularia oryzae)
- Symptoms: Spindle-shaped or diamond-shaped spots with grey-white centers and reddish-brown borders on leaves.
- Treatment: Drain field water, avoid excess urea, and spray Tricyclazole 75% WP (0.6 g/liter) or Isoprothiolane 40% EC (1.5 ml/liter).
""",
    "cotton_advisory.txt": """Crop: Cotton - Telangana Agronomic & Leaf Disease Guide
Model Routing: cotton (best_CottonDisease_Clean.pt)

1. Cotton Bacterial Blight / Angular Leaf Spot (Xanthomonas citri pv. malvacearum)
- Symptoms: Water-soaked, angular dark green lesions bounded by leaf veins that turn dark brown to black and cause premature leaf drop.
- Immediate Action: Remove severely infected lower leaves and avoid overhead sprinkler irrigation.
- Chemical Control: Spray Copper Oxychloride 50% WP (2.5 to 3 g/liter of water) at 15-day intervals upon early detection.
- Prevention: Use acid-delinted, certified seeds, destroy post-harvest cotton stalks, and practice non-host crop rotation.

2. Cotton Alternaria Leaf Spot & Grey Mildew
- Symptoms: Brown circular spots with concentric rings (Alternaria) or angular pale translucent patches with white powdery growth underneath (Grey Mildew).
- Immediate Action: Maintain proper plant spacing for canopy airflow and avoid waterlogging in black cotton soils.
- Chemical Control: Spray Mancozeb 75% WP (2.5 g/liter) or Propiconazole 25% EC (1 ml/liter) or Azoxystrobin 23% SC (1 ml/liter).
- Nutrient Management: Apply foliar spray of 1% Magnesium Sulphate + 1% Urea or Potassium Nitrate (13:0:45) at 10 g/liter during boll development to prevent leaf reddening.
""",
    "chilli_advisory.txt": """Crop: Chilli (and Bell Pepper) - Telangana Agronomic & Leaf Disease Guide
Model Routing: multicrop (best_MultiCrop_Clean.pt)

1. Chilli Cercospora Leaf Spot / Frog-Eye Leaf Spot
- Symptoms: Circular spots with light grey centers and dark brown borders on leaves, leading to yellowing and defoliation.
- Immediate Action: Collect and destroy fallen infected leaves and avoid late-evening overhead watering.
- Chemical Control: Spray Mancozeb 75% WP (2.5 g/liter of water) or Carbendazim 12% + Mancozeb 63% WP (2 g/liter) at 10 to 12 day intervals.
- Prevention: Treat seeds with Thiram or Carbendazim (2 g/kg) and rotate chilli with cereals or pulses.

2. Chilli Leaf Curl Virus Complex (Whitefly / Thrips Vector)
- Symptoms: Upward or downward curling, puckering, thickening of leaf veins, stunted plant growth, and flower drop.
- Immediate Action: Uproot and bury severely infected plants early to prevent virus spread across the plot.
- Vector Control: Install yellow and blue sticky traps (10 to 12 per acre). Spray Neem Oil 1500 ppm (3 ml/liter) or recommended systemic insecticides against whiteflies and thrips.
- Prevention: Raise seedlings under insect-proof net houses and keep field borders free of weed hosts.
""",
    "banana_advisory.txt": """Crop: Banana - Telangana Agronomic & Leaf Disease Guide
Model Routing: multicrop (best_MultiCrop_Clean.pt)

1. Banana Yellow & Black Sigatoka Leaf Spot (Mycosphaerella spp.)
- Symptoms: Pale yellow streaks parallel to leaf veins that enlarge into dark brown or black necrotic patches, drying out large leaf areas.
- Immediate Action: Prune and burn heavily infected older leaves to lower fungal spore load and improve air circulation.
- Chemical Control: Spray Propiconazole 25% EC (1 ml/liter of water) or Mancozeb 75% WP (2.5 g/liter) mixed with a non-ionic wetting/sticking agent for better adhesion on waxy banana leaves.
- Nutrient & Water Management: Ensure proper field drainage to prevent waterlogging and apply recommended Muriate of Potash (MOP) split doses.

2. Banana Cordana Leaf Spot
- Symptoms: Large oval pale-brown spots with bright yellow halos, commonly near leaf margins.
- Treatment: Remove affected leaves, maintain clean weed-free basin spacing, and apply protective Mancozeb or Copper Oxychloride sprays.
""",
    "cauliflower_advisory.txt": """Crop: Cauliflower - Telangana Agronomic & Leaf Disease Guide
Model Routing: multicrop (best_MultiCrop_Clean.pt)

1. Cauliflower Alternaria Leaf Spot (Black Spot)
- Symptoms: Small dark circular spots that enlarge with concentric target-like rings and yellow halos on older leaves.
- Immediate Action: Remove infected lower outer leaves and avoid overhead irrigation late in the day.
- Chemical Control: Spray Mancozeb 75% WP (2 g/liter of water) or Chlorothalonil 75% WP (2 g/liter) at first sign of spots.
- Prevention: Follow a 2 to 3 year crop rotation away from brassica crops (cabbage, cauliflower, radish) and use hot-water or fungicide-treated seeds.

2. Cauliflower Downy Mildew
- Symptoms: Angular yellow spots on the upper leaf surface with white-grey downy fungal growth on the underside during cool, humid mornings.
- Chemical Control: Spray Metalaxyl 8% + Mancozeb 64% WP (2 g/liter of water) or Cymoxanil + Mancozeb (2 g/liter), strictly observing pre-harvest waiting periods.
""",
    "groundnut_advisory.txt": """Crop: Groundnut (Peanut) - Telangana Agronomic & Leaf Disease Guide
Model Routing: multicrop (best_MultiCrop_Clean.pt)

1. Groundnut Early & Late Tikka Leaf Spot (Cercospora spp.)
- Symptoms: Dark brown to black circular spots surrounded by yellow halos (Early Leaf Spot) or darker spots without prominent halos on the lower surface (Late Leaf Spot), causing heavy defoliation.
- Immediate Action: Inspect lower canopy leaves starting 30 to 35 days after sowing.
- Chemical Control: Spray Chlorothalonil 75% WP (2 g/liter of water) or Hexaconazole 5% EC (2 ml/liter) or Carbendazim + Mancozeb (2 g/liter).
- Prevention: Remove volunteer groundnut plants, deep-plough crop residues, and rotate with sorghum, maize, or pearl millet.

2. Groundnut Rust (Puccinia arachidis)
- Symptoms: Orange-red powdery pustules on the lower leaf surface; leaves turn brown, curl, and dry prematurely while staying attached to stems.
- Chemical Control: Spray Hexaconazole 5% EC (2 ml/liter) or Propiconazole 25% EC (1 ml/liter) or Mancozeb 75% WP (2.5 g/liter) as soon as pustules appear.
""",
    "radish_advisory.txt": """Crop: Radish - Telangana Agronomic & Leaf Disease Guide
Model Routing: multicrop (best_MultiCrop_Clean.pt)

1. Radish Alternaria Leaf Blight
- Symptoms: Small yellowish-brown spots turning dark brown/black with concentric rings, causing premature yellowing and leaf death.
- Immediate Action: Thin overcrowded rows to improve airflow and avoid excessive leaf wetness.
- Chemical Control: Spray Mancozeb 75% WP (2 g/liter of water) early in the crop cycle, strictly observing pre-harvest intervals before pulling roots.
- Prevention: Sow clean certified seed on well-drained raised beds and rotate away from cruciferous crops.

2. Radish White Rust (Albugo candida)
- Symptoms: Raised white shiny blister-like pustules on the underside of leaves with pale yellow patches on the upper surface.
- Chemical Control: Remove heavily infected leaves, keep plots weed-free, and spray Metalaxyl 8% + Mancozeb 64% WP (2 g/liter) if detected early.
""",
}


def main():
    for filename, content in CROP_GUIDES.items():
        file_path = RAG_DOCS_DIR / filename
        file_path.write_text(content.strip() + "\n", encoding="utf-8")
        print(f"Created: {file_path}")


if __name__ == "__main__":
    main()