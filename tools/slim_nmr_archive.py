"""Make a small copy of the NMR archive that holds only what the analysis reads.

The full 08_Batch_Distillation_Plant_M-202210_NMR_Composition.zip is about 6.4 GB,
mostly raw spectra. The analysis reads only:
  * tabular composition files   (<top>/tabular/...csv)
  * aligned composition files   (<top>/timeseries/...csv)
  * raw acquisition headers     (<top>/raw_spectra/.../acqu.par), for the clock audit

The script first checks the full archive against its published SHA-256, then copies
those entries, with their paths unchanged, into a new ZIP. Nothing is extracted to disk.

Usage (Windows, macOS or Linux, Python 3.9+, no extra packages):
    python slim_nmr_archive.py 08_Batch_Distillation_Plant_M-202210_NMR_Composition.zip
writes 08_Batch_Distillation_Plant_M-202210_NMR_Composition_slim.zip next to it.
"""

import hashlib
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

EXPECTED = "B72AF76ED99889322D261769F2DB826FB36D046230D5EF7E6E5043744BF3E44E"


def wanted(name):
    parts = name.split("/")
    if len(parts) < 3 or name.endswith("/"):
        return False
    if parts[1] in ("tabular", "timeseries") and name.endswith(".csv"):
        return True
    return parts[1] == "raw_spectra" and parts[-1] == "acqu.par"


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    source = Path(sys.argv[1])
    print(f"Checking SHA-256 of {source.name} ({source.stat().st_size / 1e9:.2f} GB)...", flush=True)
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    if digest.hexdigest().upper() != EXPECTED:
        print("WARNING: checksum differs from Zenodo release 1.1.3:", digest.hexdigest().upper())
    else:
        print("Checksum matches Zenodo release 1.1.3.")
    target = source.with_name(source.stem + "_slim.zip")
    counts = {"tabular": 0, "timeseries": 0, "raw_spectra": 0}
    with ZipFile(source) as full, ZipFile(target, "w", ZIP_DEFLATED) as slim:
        for info in full.infolist():
            if wanted(info.filename):
                slim.writestr(info, full.read(info.filename), compress_type=ZIP_DEFLATED)
                counts[info.filename.split("/")[1]] += 1
    print("Copied", counts)
    print(f"Wrote {target.name} ({target.stat().st_size / 1e6:.1f} MB). Upload this file.")
    if not counts["tabular"] or not counts["timeseries"]:
        print("WARNING: no tabular or timeseries files found; the archive layout differs from what the code expects.")


if __name__ == "__main__":
    main()
