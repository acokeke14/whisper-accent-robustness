"""Prepare L2-ARCTIC and CMU ARCTIC for Whisper: 16 kHz mono FLAC + one manifest CSV.

Uses only the standard library and ffmpeg (both available in Colab).
"""
import csv
import re
import shutil
import subprocess
import tarfile
import urllib.request
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SAMPLE_RATE = 16_000

# Speaker -> (first language, gender), as listed in the L2-ARCTIC README.
L2_SPEAKERS = {
    "ABA": ("Arabic", "M"), "SKA": ("Arabic", "F"), "YBAA": ("Arabic", "M"), "ZHAA": ("Arabic", "F"),
    "BWC": ("Mandarin", "M"), "LXC": ("Mandarin", "F"), "NCC": ("Mandarin", "F"), "TXHC": ("Mandarin", "M"),
    "ASI": ("Hindi", "M"), "RRBI": ("Hindi", "M"), "SVBI": ("Hindi", "F"), "TNI": ("Hindi", "F"),
    "HJK": ("Korean", "F"), "HKK": ("Korean", "M"), "YDCK": ("Korean", "F"), "YKWK": ("Korean", "M"),
    "EBVS": ("Spanish", "M"), "ERMS": ("Spanish", "M"), "MBMPS": ("Spanish", "F"), "NJS": ("Spanish", "F"),
    "HQTV": ("Vietnamese", "M"), "PNV": ("Vietnamese", "F"), "THV": ("Vietnamese", "F"), "TLV": ("Vietnamese", "M"),
}

# CMU ARCTIC speakers reading the same prompts: 4 US English, plus 3 other accents.
CMU_SPEAKERS = {
    "bdl": ("US English", "M"), "slt": ("US English", "F"),
    "clb": ("US English", "F"), "rms": ("US English", "M"),
    "jmk": ("Canadian English", "M"), "awb": ("Scottish English", "M"),
    "ksp": ("Indian English", "M"),
}
# As of Nov 2026 only plain http on festvox.org works, with unversioned file names.
CMU_MIRRORS = ["http://festvox.org/cmu_arctic/packed/", "http://www.speech.cs.cmu.edu/cmu_arctic/packed/"]
CMU_NAMES = ["cmu_us_{s}_arctic.tar.bz2", "cmu_us_{s}_arctic-0.95-release.tar.bz2",
             "cmu_us_{s}_arctic-0.90-release.tar.bz2"]

MANIFEST_FIELDS = ["corpus", "speaker", "accent", "gender", "utterance", "prompt_set",
                   "duration_s", "path", "text"]


def to_flac(src, dst):
    """Convert any audio file to 16 kHz mono 16-bit FLAC."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src),
                    "-ac", "1", "-ar", str(SAMPLE_RATE), "-sample_fmt", "s16", str(dst)],
                   check=True)


def wav_duration(path):
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def prompt_set(utterance):
    """ARCTIC prompts come in an 'a' set and a 'b' set (arctic_a0001, arctic_b0001)."""
    match = re.match(r"arctic_([ab])\d+", utterance)
    return match.group(1) if match else ""


def unpack_l2arctic(archive, work_dir):
    """Unpack the release (zip or tar), including the per-speaker zips inside it."""
    work_dir.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            z.extractall(work_dir)
    else:
        with tarfile.open(archive) as t:
            t.extractall(work_dir)
    for inner in sorted(work_dir.rglob("*.zip")):
        if inner.stem.startswith("suitcase"):
            continue  # spontaneous-speech subset, not used
        with zipfile.ZipFile(inner) as z:
            z.extractall(inner.parent)
        inner.unlink()
    return work_dir


def check_l2arctic_speakers(work_dir):
    """Compare speaker folders found with the expected 24, and show the README's speaker table."""
    found = {d.parent.name for d in work_dir.rglob("wav") if "suitcase" not in str(d)}
    print(f"Speaker folders found: {len(found)}")
    missing = sorted(set(L2_SPEAKERS) - found)
    unknown = sorted(found - set(L2_SPEAKERS))
    print("  missing from download:", missing or "none")
    print("  not in speaker table:", unknown or "none")
    readmes = sorted(work_dir.rglob("README.md"))
    if readmes:
        lines = readmes[0].read_text(encoding="utf-8", errors="replace").splitlines()
        table = [l for l in lines if any(f"|{s}|" in l.replace(" ", "") for s in L2_SPEAKERS)]
        print("\nREADME speaker rows (check first language and gender):")
        print("\n".join(table) if table else "  (no speaker table found in README.md)")


def l2arctic_rows(work_dir, out_dir):
    """Yield (source wav, target flac, manifest row) for every L2-ARCTIC utterance."""
    for wav_dir in sorted(work_dir.rglob("wav")):
        speaker = wav_dir.parent.name
        if speaker not in L2_SPEAKERS or "suitcase" in str(wav_dir):
            continue
        accent, gender = L2_SPEAKERS[speaker]
        for wav in sorted(wav_dir.glob("*.wav")):
            transcript = wav_dir.parent / "transcript" / f"{wav.stem}.txt"
            if not transcript.exists():
                continue
            text = transcript.read_text(encoding="utf-8", errors="replace").strip()
            dst = out_dir / "l2arctic" / speaker / f"{wav.stem}.flac"
            yield wav, dst, {"corpus": "l2arctic", "speaker": speaker, "accent": accent,
                             "gender": gender, "utterance": wav.stem,
                             "prompt_set": prompt_set(wav.stem), "text": text}


def download_cmu_speaker(speaker, work_dir):
    """Download one CMU ARCTIC speaker, trying each mirror and release version."""
    work_dir.mkdir(parents=True, exist_ok=True)
    for mirror in CMU_MIRRORS:
        for pattern in CMU_NAMES:
            name = pattern.format(s=speaker)
            target = work_dir / name
            try:
                urllib.request.urlretrieve(mirror + name, target)
            except Exception:
                target.unlink(missing_ok=True)
                continue
            if not tarfile.is_tarfile(target):
                target.unlink()
                continue
            with tarfile.open(target) as t:
                t.extractall(work_dir)
            target.unlink()
            return
    raise RuntimeError(f"Could not download CMU ARCTIC speaker {speaker}")


def cmu_rows(work_dir, out_dir):
    for speaker, (accent, gender) in CMU_SPEAKERS.items():
        matches = list(work_dir.glob(f"cmu_us_{speaker}_arctic*/etc/txt.done.data"))
        if not matches:
            print(f"  CMU speaker {speaker} not found, skipped")
            continue
        root = matches[0].parent.parent
        for line in matches[0].read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r'\(\s*(\S+)\s+"(.*)"\s*\)', line.strip())
            if not m:
                continue
            utterance, text = m.groups()
            wav = root / "wav" / f"{utterance}.wav"
            if wav.exists():
                dst = out_dir / "cmu_arctic" / speaker / f"{utterance}.flac"
                yield wav, dst, {"corpus": "cmu_arctic", "speaker": speaker, "accent": accent,
                                 "gender": gender, "utterance": utterance,
                                 "prompt_set": prompt_set(utterance), "text": text}


def convert_all(rows, out_dir, workers=8):
    """Convert every file (skipping ones already done) and return manifest rows."""
    rows = list(rows)

    def work(item):
        src, dst, row = item
        if not dst.exists():
            to_flac(src, dst)
        row["duration_s"] = round(wav_duration(src), 3)
        row["path"] = dst.relative_to(out_dir).as_posix()
        return row

    done = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(work, rows), start=1):
            done.append(row)
            if i % 2000 == 0 or i == len(rows):
                print(f"  converted {i}/{len(rows)}")
    return done


def write_manifest(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["corpus"], r["speaker"], r["utterance"])))


def summarise(rows):
    from collections import defaultdict
    stats = defaultdict(lambda: [0, 0.0, set()])
    for r in rows:
        s = stats[(r["corpus"], r["accent"])]
        s[0] += 1
        s[1] += float(r["duration_s"])
        s[2].add(r["speaker"])
    print(f"\n{'corpus':<11} {'accent':<18} {'speakers':>8} {'utterances':>10} {'hours':>6}")
    for (corpus, accent), (n, secs, spk) in sorted(stats.items()):
        print(f"{corpus:<11} {accent:<18} {len(spk):>8} {n:>10} {secs / 3600:>6.2f}")
    print(f"{'total':<30} {sum(len(s[2]) for s in stats.values()):>8} {len(rows):>10} "
          f"{sum(s[1] for s in stats.values()) / 3600:>6.2f}")


def dir_size_gb(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file()) / 1e9
