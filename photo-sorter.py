#!/usr/bin/env python3
"""Sort photos and videos into year/month folders by the date they were taken.

Files are copied, never moved: the originals are left untouched.
"""

import argparse
import errno
import filecmp
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

PHOTO_EXTENSIONS = set(
    # Common formats
    "jpg jpeg jpe jfif png gif bmp tif tiff webp heic heif hif avif jxl jp2 psd "
    # Camera RAW formats
    "dng cr2 cr3 crw nef nrw arw srf sr2 raf orf rw2 rwl pef srw x3f raw 3fr "
    "fff iiq mef mos mrw erf kdc dcr gpr".split()
)
VIDEO_EXTENSIONS = set(
    "mp4 mov m4v qt avi mkv webm wmv asf flv f4v mpg mpeg mpe m2v mts m2ts vob "
    "3gp 3g2 ogv mxf dv insv 360 lrv".split()
)
MEDIA_EXTENSIONS = PHOTO_EXTENSIONS | VIDEO_EXTENSIONS

# Metadata tags holding the capture date, best first. CreationDate is Apple's
# local-time tag for videos; plain video CreateDate is stored in UTC.
DATE_TAGS = (
    "DateTimeOriginal",
    "CreationDate",
    "CreateDate",
    "MediaCreateDate",
    "CreationTime",
)
# What devices write when their clock was never set.
PLACEHOLDER_DATES = {(1904, 1, 1), (1970, 1, 1)}

UNKNOWN_FOLDER = "unknown"
PICTURES_FOLDER = "pictures"
VIDEOS_FOLDER = "videos"
BATCH_SIZE = 200
TEMP_NAME = ".photo-sorter.part"


def positive_int(text):
    if not text.isdecimal() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"must be a whole number above 0: {text}")
    return int(text)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="photo-sorter.py",
        description="Copy photos and videos into OUTPUT/YEAR/MONTH folders by the "
        "date they were taken, or the date the file was created if that is unknown. "
        "Originals are never changed.",
        epilog="examples:\n"
        "  photo-sorter.py -i pics -o sorted\n"
        "  photo-sorter.py -i pics,phone/IMG_1.JPG -i camera -r -o .\n"
        "  photo-sorter.py -i pics -o sorted --year-month\n\n"
        "Requires exiftool (https://exiftool.org).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-i",
        "--input",
        action="append",
        metavar="PATH[,PATH...]",
        help="input files or folders, comma separated; can be given several times",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="FOLDER",
        help="output folder (required); created if it does not exist",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="also include all folders below the input folders",
    )
    parser.add_argument(
        "-y",
        "--year-month",
        action="store_true",
        help="use one folder per month (2007-01) instead of nested folders (2007/01)",
    )
    parser.add_argument(
        "-s",
        "--separate-video",
        action="store_true",
        help=f"sort into two subfolders, '{PICTURES_FOLDER}' and '{VIDEOS_FOLDER}'",
    )
    # Accept the common misspelling too, without listing it in the help.
    parser.add_argument(
        "--seperate-video",
        dest="separate_video",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "-n",
        "--max-n-files",
        type=positive_int,
        metavar="N",
        help="copy at most N files; ignored duplicates do not count, so running "
        "the same command again copies the next N",
    )
    parser.add_argument(
        "--not-created",
        action="store_true",
        help="put files without a date taken in the folder "
        f"'{UNKNOWN_FOLDER}' instead of using the date the file was created",
    )
    parser.add_argument(
        "--no-png",
        action="store_true",
        help=f"put all PNG files in the folder '{UNKNOWN_FOLDER}'",
    )
    return parser


def parse_inputs(values):
    """Split comma-separated values, allowing for real paths containing commas."""
    paths = []
    for value in values:
        parts = [value] if os.path.exists(value) else value.split(",")
        paths += [Path(part.strip()).expanduser() for part in parts if part.strip()]
    return paths


def is_media(path):
    # "._name" files are macOS resource forks, not real photos.
    return (
        path.suffix[1:].lower() in MEDIA_EXTENSIONS and not path.name.startswith("._")
    )


def find_files(inputs, recursive, output):
    """Return (media files, Counter of skipped files by extension)."""
    media = {}  # used as an ordered set, so overlapping inputs count once
    skipped = Counter()

    def add(path):
        if is_media(path):
            media[path.resolve()] = None
        else:
            skipped[path.suffix.lower() or "no extension"] += 1

    def warn(error):
        print(f"warning: cannot read folder: {error}", file=sys.stderr)

    for source in inputs:
        if not source.is_dir():
            add(source)
            continue
        for folder, subfolders, names in os.walk(source, onerror=warn):
            folder = Path(folder)
            # Do not pick up our own results when output lies inside an input.
            subfolders[:] = sorted(
                name
                for name in subfolders
                if recursive and (folder / name).resolve() != output
            )
            for name in sorted(names):
                if (folder / name).is_file():
                    add(folder / name)
    return list(media), skipped


def parse_date(text):
    """Parse the leading 'YYYY:MM:DD' of a metadata value, or return None."""
    match = re.match(r"(\d{4})[:-](\d\d)[:-](\d\d)", str(text))
    if not match:
        return None
    year, month, day = map(int, match.groups())
    if (year, month, day) in PLACEHOLDER_DATES:
        return None
    try:
        return datetime(year, month, day)
    except ValueError:  # e.g. 0000:00:00
        return None


def file_created(path):
    """Return the file's creation date according to the file system, or None.

    Copying a file resets its creation time but usually keeps the modified time,
    so the earlier of the two is closest to the truth. Python cannot read the
    creation time on Linux; the modified time is used alone there.
    """
    try:
        info = path.stat()
        created = min(info.st_mtime, getattr(info, "st_birthtime", info.st_mtime))
        date = datetime.fromtimestamp(created)
    except (OSError, OverflowError, ValueError):
        return None
    return None if (date.year, date.month, date.day) in PLACEHOLDER_DATES else date


def read_dates(files):
    """Return the capture date (or None) of each file, in the same order."""
    command = ["exiftool", "-json", "-q", "-q", "-api", "QuickTimeUTC=1"]
    command += [f"-{tag}" for tag in DATE_TAGS]
    result = subprocess.run(command + [str(f) for f in files], capture_output=True)
    try:
        records = json.loads(result.stdout.decode("utf-8", "replace") or "[]")
    except json.JSONDecodeError:
        records = []
    if len(records) != len(files):
        # A file vanished or broke the batch; retry singly to find which one.
        if len(files) > 1:
            return [read_dates([f])[0] for f in files]
        error = result.stderr.decode("utf-8", "replace").strip()
        print(f"warning: no metadata from {files[0]}: {error}", file=sys.stderr)
        return [None]
    return [
        next(filter(None, (parse_date(r.get(tag, "")) for tag in DATE_TAGS)), None)
        for r in records
    ]


def copy_file(source, folder):
    """Copy source into folder without ever overwriting a different file.

    Returns "copied", "renamed" or "identical" (already there, not copied).
    """
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / source.name
    number = 0
    while os.path.lexists(target):
        if target.is_file() and filecmp.cmp(source, target, shallow=False):
            return "identical"
        number += 1
        target = folder / f"{source.stem}_{number}{source.suffix}"

    # Copy under a temporary name so an interruption leaves no half-written photo.
    temporary = folder / TEMP_NAME
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return "renamed" if number else "copied"


def main():
    parser = build_parser()
    if len(sys.argv) == 1:
        parser.print_help()
        return 0
    args = parser.parse_args()

    inputs = parse_inputs(args.input or [])
    if not inputs:
        parser.error("no input given; use -i/--input to choose files or folders")
    if not args.output:
        parser.error("no output folder given; use -o/--output (. for current folder)")
    missing = [str(path) for path in inputs if not path.exists()]
    if missing:
        parser.error(f"input does not exist: {', '.join(missing)}")
    if not shutil.which("exiftool"):
        parser.error(
            "exiftool is not installed. Install it with "
            "'sudo apt install libimage-exiftool-perl' (Debian/Ubuntu), "
            "'brew install exiftool' (macOS), or from https://exiftool.org"
        )
    output = Path(args.output).expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        parser.error(f"cannot create output folder: {error}")

    files, skipped = find_files(inputs, args.recursive, output)
    print(f"Found {len(files)} photos and videos.")

    results = Counter()
    unknown = 0
    by_created = 0
    processed = 0
    for start in range(0, len(files), BATCH_SIZE):
        if results["copied"] + results["renamed"] == args.max_n_files:
            break
        batch = files[start : start + BATCH_SIZE]
        for source, date in zip(batch, read_dates(batch)):
            if results["copied"] + results["renamed"] == args.max_n_files:
                break
            processed += 1
            if args.no_png and source.suffix.lower() == ".png":
                date = None
            elif not date and not args.not_created:
                date = file_created(source)
                by_created += date is not None
            base = output
            if args.separate_video:
                is_video = source.suffix[1:].lower() in VIDEO_EXTENSIONS
                base = output / (VIDEOS_FOLDER if is_video else PICTURES_FOLDER)
            if date:
                separator = "-" if args.year_month else "/"
                folder = base / f"{date.year:04}{separator}{date.month:02}"
            else:
                folder = base / UNKNOWN_FOLDER
                unknown += 1
            try:
                results[copy_file(source, folder)] += 1
            except OSError as error:
                if error.errno in (errno.ENOSPC, errno.EDQUOT):
                    sys.exit(
                        f"error: the output disk is full, stopped after copying "
                        f"{results['copied'] + results['renamed']} out of "
                        f"{len(files)} files"
                    )
                results["failed"] += 1
                print(f"error: could not copy {source}: {error}", file=sys.stderr)
        print(f"  {processed}/{len(files)} processed", flush=True)

    copied = results["copied"] + results["renamed"]
    print(f"Copied:             {copied} out of {len(files)} files")
    print(f"  of which renamed: {results['renamed']} (name already taken)")
    if processed < len(files):
        print(
            f"Not processed:      {len(files) - processed} "
            f"(stopped by --max-n-files {args.max_n_files})"
        )
    print(
        f"Ignored duplicates: {results['identical']} "
        "(same name and content already in output)"
    )
    print(f"By file date:       {by_created} (no date taken; used file creation date)")
    print(f"In '{UNKNOWN_FOLDER}':       {unknown}")
    if skipped:
        kinds = ", ".join(f"{ext}: {n}" for ext, n in skipped.most_common())
        print(f"Not photo/video:    {skipped.total()} ({kinds})")
    if results["failed"]:
        print(f"Failed:             {results['failed']}")
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted; run the same command again to continue.", file=sys.stderr)
        sys.exit(130)
