
import random
import shutil
from pathlib import Path

import pandas as pd

from ml.ensemble_inference import EnsembleSkinLesionInferenceEngine

# Project paths
ROOT = Path.cwd()
CSV_PATH = ROOT / "artifacts" / "splits.csv"
OUTPUT_DIR = ROOT / "correct_test_samples"

# Previous 21 samples: exclude these IDs
OLD_IDS = {
    "ISIC_0026769", "ISIC_0025661", "ISIC_0031633",
    "ISIC_0024698", "ISIC_0032212", "ISIC_0029828",
    "ISIC_0027613", "ISIC_0032468", "ISIC_0029760",
    "ISIC_0030486", "ISIC_0029028", "ISIC_0027125",
    "ISIC_0029486", "ISIC_0031901", "ISIC_0028163",
    "ISIC_0034093", "ISIC_0026321", "ISIC_0025467",
    "ISIC_0029915", "ISIC_0024913", "ISIC_0032329",
}

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

# Load only the held-out test dataset
data = pd.read_csv(CSV_PATH)
test_data = data[data["split"] == "test"].copy()

test_data = test_data[
    ~test_data["image_id"].isin(OLD_IDS)
]

# Shuffle candidates so we don't simply reuse the previous selection
test_data = test_data.sample(frac=1, random_state=42).reset_index(drop=True)

# Initialize your actual three-model ensemble
engine = EnsembleSkinLesionInferenceEngine(
    artifacts_dir=ROOT / "artifacts"
)
engine.load_if_needed()

OUTPUT_DIR.mkdir(exist_ok=True)

selected = {label: 0 for label in CLASSES}
results = []

print("Checking held-out test images using your ensemble...")

for row in test_data.itertuples(index=False):

    if all(selected[c] >= 3 for c in CLASSES):
        break

    actual = row.dx

    if actual not in CLASSES or selected[actual] >= 3:
        continue

    image_path = Path(row.image_path)

    if not image_path.is_file():
        continue

    try:
        prediction = engine.analyze_bytes(
            image_path.read_bytes(),
            overlay_alpha=0.45,
        )

        predicted = prediction["predicted_class"]

        if predicted != actual:
            continue

        destination = OUTPUT_DIR / (
            f"{actual}_{row.image_id}.jpg"
        )

        shutil.copy2(image_path, destination)

        selected[actual] += 1

        results.append({
            "image_id": row.image_id,
            "actual_class": actual,
            "predicted_class": predicted,
            "confidence": prediction["calibrated_confidence"],
            "image_path": str(destination),
        })

        print(
            f"CORRECT: {row.image_id} | "
            f"{actual} | "
            f"{prediction['calibrated_confidence']:.4f}"
        )

    except Exception as error:
        print(f"Skipped {row.image_id}: {error}")

# Save verification report
pd.DataFrame(results).to_csv(
    OUTPUT_DIR / "prediction_report.csv",
    index=False,
)

print("\nFINAL RESULTS")

for class_name, count in selected.items():
    print(f"{class_name}: {count}/3")

print(f"\nTotal correctly predicted images: {len(results)}/21")
print(f"Output folder: {OUTPUT_DIR.resolve()}")

if len(results) == 21:
    print("SUCCESS: All 21 samples were correctly predicted.")
else:
    print("Some classes did not have 3 correctly predicted samples.")
