"""Generate local synthetic CSV files."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nexus_intelligence.data.synthetic import generate_demo_data

users, items, interactions = generate_demo_data()
out = ROOT / "data" / "synthetic"
out.mkdir(parents=True, exist_ok=True)
users.to_csv(out / "users.csv", index=False)
items.to_csv(out / "content.csv", index=False)
interactions.to_csv(out / "interactions.csv", index=False)
print(f"Generated {len(users)} users, {len(items)} items and {len(interactions)} interactions in {out}")
