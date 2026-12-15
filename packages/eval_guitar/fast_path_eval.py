"""Guitar-only fast path experiment: which audio do we feed the guitar transcriber?

Variants (separation step -> guitar-fl transcriber on the result):
  sw      BS-RoFormer SW 6-stem guitar stem (current default, overlap per env)
  6s      htdemucs_6s guitar stem
  becr    becruily Mel-RoFormer guitar (single target) on the full mix
  mix     no separation: transcriber straight on the mix
Scores note F1 (onset 50 ms, pitch) and, on no-guitar versions of each song, how many
guitar notes are invented per minute. Times each step.
"""
import json, os, sys, time
import numpy as np, soundfile as sf, mir_eval
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from musifind_separation import audio as A, separate as S, guitar_roformer as GR
from musifind_transcribe import engines as E, core as C

TD = os.environ.get("MUSIFIND_TESTDATA", "testdata")
RD = os.environ.get("MUSIFIND_REAL", "real")
OUT = os.environ.get("MUSIFIND_EVAL_OUT", "fast_path_out")
os.makedirs(OUT, exist_ok=True)
VARIANTS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["mix", "6s", "becr", "sw"]


def load(p):
    x, sr = sf.read(p, dtype="float32", always_2d=True)
    x = x.T
    if sr != 44100:
        import soxr
        x = soxr.resample(x.T, sr, 44100).T
    if x.shape[0] == 1:
        x = np.repeat(x, 2, 0)
    return np.ascontiguousarray(x)


def cases():
    out = []
    for s in ("pop_100bpm", "rock_132bpm", "waltz_84bpm"):
        t = json.load(open(f"{TD}/{s}/truth.json"))["instruments"]["guitar"]
        ref = [(n["start"], n["end"], n["pitch"]) for n in t]
        mix = load(f"{TD}/{s}/mix.wav")
        nog = sum(load(f"{TD}/{s}/{k}.wav") for k in ("piano", "bass", "drums"))
        out.append(("syn_" + s, mix, nog, ref))
    for s in sorted(os.listdir(RD)):
        t = json.load(open(f"{RD}/{s}/truth.json"))["notes"]
        ref = [(n["onset_s"], n["offset_s"], round(n["midi"])) for n in t]
        mix = load(f"{RD}/{s}/mix.wav")
        nog = mix - load(f"{RD}/{s}/guitar.wav")
        out.append((s, mix, nog, ref))
    return out


def separate(v, x):
    t = time.perf_counter()
    if v == "mix":
        g = x
    elif v == "sw":
        g = S.run_backend("roformer_sw", x, lambda f: None)["guitar"]
    elif v == "6s":
        g = S.run_backend("htdemucs_6s", x, lambda f: None)["guitar"]
    elif v == "becr":
        g = GR.separate(x, lambda f: None)
    return g, time.perf_counter() - t


def notes_of(path):
    t = time.perf_counter()
    notes, _ = E.hr_guitar_notes(path)
    dt = time.perf_counter() - t
    lo, hi = C.GUITAR_RANGE
    notes = [n for n in notes if lo <= n.pitch <= hi]
    notes = C._drop_harmonic_ghosts(notes, __import__("collections").defaultdict(int))
    return notes, dt


def f1(ref, est):
    if not est:
        return 0.0, 0.0, 0.0
    ri = np.array([[a, max(b, a + 0.01)] for a, b, _ in ref]); rp = np.array([mir_eval.util.midi_to_hz(p) for *_, p in ref])
    ei = np.array([[n.onset, max(n.offset, n.onset + 0.01)] for n in est]); ep = np.array([mir_eval.util.midi_to_hz(n.pitch) for n in est])
    p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, onset_tolerance=0.05, offset_ratio=None)
    return p, r, f


res = []
E._hr_guitar_model()  # warm
for name, mix, nog, ref in cases():
    dur = mix.shape[1] / 44100
    for v in VARIANTS:
        row = {"case": name, "variant": v, "dur_s": round(dur, 1)}
        for tag, x in (("g", mix), ("nog", nog)):
            g, ts = separate(v, x)
            p = f"{OUT}/{name}_{v}_{tag}.wav"
            sf.write(p, g.T, 44100, subtype="FLOAT")
            notes, tt = notes_of(p)
            if tag == "g":
                pr, rc, ff = f1(ref, notes)
                row.update(sep_s=round(ts, 2), tr_s=round(tt, 2), P=round(pr, 3), R=round(rc, 3), F1=round(ff, 3), n=len(notes), n_ref=len(ref))
            else:
                row.update(nog_notes_per_min=round(len(notes) / dur * 60, 1),
                           nog_rms_db=round(float(10 * np.log10(np.mean(g ** 2) / np.mean(x ** 2) + 1e-12)), 1))
        print(json.dumps(row), flush=True)
        res.append(row)
json.dump(res, open(f"fast_path_results.json", "w"), indent=1)
