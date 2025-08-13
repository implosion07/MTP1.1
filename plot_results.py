import argparse, os, pandas as pd
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", required=True, help="runs/<run_id>")
    args = ap.parse_args()
    rounds_csv = os.path.join(args.log_dir, "round_metrics.csv")
    if not os.path.exists(rounds_csv):
        raise FileNotFoundError(rounds_csv)
    df = pd.read_csv(rounds_csv)
    # Plot accuracy per round (cluster_id -1 for global)
    for strategy in df["strategy"].unique():
        df_s = df[df["strategy"]==strategy]
        piv = df_s[df_s["metric"]=="val_acc"].pivot_table(index="round", columns="cluster_id", values="value", aggfunc="mean")
        # plot
        plt.figure()
        for col in piv.columns:
            plt.plot(piv.index, piv[col], label=f"cluster {col}")
        plt.xlabel("Round")
        plt.ylabel("Val Accuracy")
        plt.title(f"{strategy}: Validation Accuracy per Round")
        plt.legend()
        out = os.path.join(args.log_dir, f"{strategy}_val_acc.png")
        plt.savefig(out, bbox_inches="tight")
        plt.close()
        # Plot per-round time (seconds)
        piv_t = df_s.groupby("round")["seconds"].max()
        plt.figure()
        plt.plot(piv_t.index, piv_t.values)
        plt.xlabel("Round")
        plt.ylabel("Seconds")
        plt.title(f"{strategy}: Time per Round")
        out = os.path.join(args.log_dir, f"{strategy}_round_time.png")
        plt.savefig(out, bbox_inches="tight")
        plt.close()
    print("Saved plots to", args.log_dir)

if __name__ == "__main__":
    main()
