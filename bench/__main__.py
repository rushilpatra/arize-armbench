import argparse
import fcntl
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=["acquire", "play", "smoke", "dev", "full", "report", "misses"],
    )
    parser.add_argument("--id")
    args = parser.parse_args()
    import requests
    from .data import W, acquire
    from .study import study
    from .report import report

    W.mkdir(exist_ok=True)
    with (W / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            m = acquire()
        except requests.RequestException as e:
            raise SystemExit(
                f"ARMBench acquisition failed ({type(e).__name__}). Check Hugging Face connectivity and retry."
            ) from None
        if args.action == "misses":
            from .observe import misses

            misses(m)
            return
        if args.action == "play":
            clip = next(c for c in m["clips"] if not args.id or args.id == c["id"])
            subprocess.run(
                ["ffplay", "-autoexit", str(W / (clip["id"] + ".mp4"))], check=True
            )
            return
        if args.action in ("smoke", "dev", "full"):
            study(m, args.action)
        report(m)


if __name__ == "__main__":
    main()
