"""Convert DWG floorplans to DXF using ODA File Converter (ezdxf.addons.odafc).

Requirements
------------
Install the free ODA File Converter from:
  https://www.opendesign.com/guestfiles/oda_file_converter

On Ubuntu/Debian you can install it with:
  sudo apt-get install -y odafileconverter        # if in repos
  OR
  Download the .deb from opendesign.com and run: sudo dpkg -i ODAFileConverter_*.deb

After installing, make sure the binary is on your PATH:
  export PATH="$PATH:/usr/bin"    # usually already there after .deb install

Usage
-----
  python scripts/convert_dwg_to_dxf.py --input-dir "CData/PIF BC" --output-dir data/cdata/dxf
  python scripts/convert_dwg_to_dxf.py --input "CData/PIF BC/FINAL CLEANED FIRST FLOOR.dwg" --output-dir data/cdata/dxf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _convert_one(dwg_path: Path, output_dir: Path, *, audit: bool = False) -> Path:
    """Convert a single DWG file to DXF, return the output DXF path."""
    try:
        from ezdxf.addons import odafc
    except ImportError as exc:
        raise ImportError("ezdxf is required. Install via: pip install ezdxf") from exc

    if not odafc.is_installed():
        raise EnvironmentError(
            "ODA File Converter is not installed or not on PATH.\n"
            "\n"
            "Install it from: https://www.opendesign.com/guestfiles/oda_file_converter\n"
            "\n"
            "On Ubuntu/Debian:\n"
            "  sudo apt-get install odafileconverter\n"
            "  OR download the .deb from opendesign.com and run:\n"
            "  sudo dpkg -i ODAFileConverter_*.deb\n"
            "\n"
            "After installation run this script again."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    dxf_path = output_dir / dwg_path.with_suffix(".dxf").name

    doc = odafc.readfile(dwg_path)
    if audit:
        auditor = doc.audit()
        if auditor.has_issues:
            print(f"  [WARN] {len(auditor.errors)} audit issues in {dwg_path.name}")

    doc.saveas(dxf_path)
    return dxf_path


def convert_directory(input_dir: Path, output_dir: Path) -> list[Path]:
    """Batch-convert all DWG files in input_dir."""
    dwg_files = sorted(input_dir.glob("**/*.dwg"))
    if not dwg_files:
        print(f"No .dwg files found in {input_dir}")
        return []

    results: list[Path] = []
    for dwg in dwg_files:
        print(f"Converting: {dwg.name} ...", end=" ", flush=True)
        try:
            dxf = _convert_one(dwg, output_dir)
            results.append(dxf)
            print(f"→ {dxf}")
        except Exception as exc:
            print(f"FAILED: {exc}")

    return results


def convert_single(input_path: Path, output_dir: Path) -> Path:
    """Convert one DWG file."""
    print(f"Converting: {input_path.name} ...", end=" ", flush=True)
    dxf = _convert_one(input_path, output_dir)
    print(f"→ {dxf}")
    return dxf


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert DWG floorplans to DXF using ODA File Converter.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage")[0].strip(),
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input-dir", type=Path, help="Directory containing .dwg files (recursive).")
    group.add_argument("--input", type=Path, help="Single .dwg file to convert.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/cdata/dxf"),
        help="Destination directory for .dxf files. (default: data/cdata/dxf)",
    )
    args = parser.parse_args()

    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    try:
        if args.input_dir:
            input_dir = args.input_dir
            if not input_dir.is_absolute():
                input_dir = PROJECT_ROOT / input_dir
            results = convert_directory(input_dir, output_dir)
            if results:
                print(f"\nConverted {len(results)} file(s) to {output_dir}")
        else:
            input_file = args.input
            if not input_file.is_absolute():
                input_file = PROJECT_ROOT / input_file
            result = convert_single(input_file, output_dir)
            print(f"\nDXF written to: {result}")
    except EnvironmentError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
