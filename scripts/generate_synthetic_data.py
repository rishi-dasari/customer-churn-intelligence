from src.synthetic import generate

import argparse
import pathlib


parser = argparse.ArgumentParser()

parser.add_argument("--out", default="data/synthetic")
parser.add_argument("--n_customers", type=int, default=1000)
parser.add_argument("--seed", type=int, default=42)

args = parser.parse_args()

out_dir = pathlib.Path(args.out)
out_dir.mkdir(parents=True, exist_ok=True)

df_customers, df_subs, df_events = generate(
    n_customers=args.n_customers,
    seed=args.seed
)

df_customers.to_csv(out_dir / "customers.csv", index=False)
df_subs.to_csv(out_dir / "subscriptions.csv", index=False)
df_events.to_csv(out_dir / "events.csv", index=False)

print(f"Files written to: {out_dir}")