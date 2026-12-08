#!/usr/bin/env python3
"""Extract the VoxEffects benchmark clips from the original DAPS clean WAVs."""

import argparse
import csv
import hashlib
import wave
from pathlib import Path


DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "protocols" / "daps_segments.csv"


def read_segment(source, row):
    start = int(row["start_sample"])
    end = int(row["end_sample"])
    rate = int(row["sample_rate"])
    with wave.open(str(source), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (rate, 1, 2):
            raise ValueError(f"{source}: expected {rate} Hz mono, 16-bit PCM")
        if not 0 <= start < end <= wav.getnframes():
            raise ValueError(f"{source}: invalid sample range [{start}, {end})")
        wav.setpos(start)
        pcm = wav.readframes(end - start)
    if hashlib.sha256(pcm).hexdigest() != row["source_slice_pcm_sha256"]:
        raise ValueError(f"{source}: PCM checksum mismatch for {row['segment_wav']}")
    return pcm, rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-dir", type=Path, required=True, help="DAPS directory containing *_clean.wav")
    parser.add_argument("--output-root", type=Path, required=True, help="Local root for the DAPS protocol paths")
    args = parser.parse_args()

    try:
        with DEFAULT_MANIFEST.open(newline="", encoding="utf-8") as file:
            segments = []
            for row in csv.DictReader(file, delimiter="|"):
                pcm, rate = read_segment(args.clean_dir / row["source_wav"], row)
                output = args.output_root / row["segment_wav"]
                if output.exists():
                    with wave.open(str(output), "rb") as wav:
                        fmt = (wav.getframerate(), wav.getnchannels(), wav.getsampwidth())
                        if fmt != (rate, 1, 2) or wav.readframes(wav.getnframes()) != pcm:
                            raise ValueError(f"{output}: existing WAV differs. Use a separate output root.")
                    continue
                segments.append((output, pcm, rate))

        for output, pcm, rate in segments:
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("xb") as file, wave.open(file, "wb") as wav:
                wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                wav.writeframes(pcm)
    except (OSError, ValueError, wave.Error, EOFError) as exc:
        parser.exit(1, f"{exc}\n")

    print(f"Wrote {len(segments)} DAPS clips under {args.output_root}")


if __name__ == "__main__":
    main()
