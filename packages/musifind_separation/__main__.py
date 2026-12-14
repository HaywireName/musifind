"""CLI: python -m musifind_separation song.mp3 [guitar|piano|drums|presence] [--quality high] [--cache DIR]"""
import argparse
import json
import sys

from . import analyze_presence, isolate, SeparationError


def main():
    ap = argparse.ArgumentParser(prog="musifind_separation")
    ap.add_argument("audio")
    ap.add_argument("target", choices=["guitar", "piano", "drums", "presence"])
    ap.add_argument("--quality", default="standard", choices=["standard", "high"])
    ap.add_argument("--cache", default="./musifind_cache")
    a = ap.parse_args()
    try:
        if a.target == "presence":
            out = analyze_presence(a.audio, a.cache)
        else:
            out = isolate(a.audio, a.target, a.cache, a.quality,
                          progress=lambda f, m: print(f"[{f*100:5.1f}%] {m}", file=sys.stderr)).to_dict()
    except SeparationError as e:
        print(json.dumps({"error": e.code, "message": e.user_message, "detail": str(e)}), file=sys.stderr)
        sys.exit(2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
