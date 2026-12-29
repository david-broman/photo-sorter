"""AI themes for photo-sorter.py; loaded only when --ai is used.

Days are the smallest unit: all photos from one day always stay together. Within
each month, days are grouped by what their pictures show, and each group is named.
"""

import base64
import hashlib
import io
import json
import math
import os
import sys
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    from PIL import Image, ImageOps
except ImportError:
    sys.exit(
        "error: --ai needs extra Python packages. Install them with:\n"
        "  python3.14 -m venv --clear .venv\n"
        "  .venv/bin/pip install -r requirements-ai.txt\n"
        "in the photo-sorter folder; the photo-sorter command then uses them.\n"
        "Python 3.12 to 3.14 works; onnxruntime does not support 3.15 yet."
    )
try:  # Optional: lets Pillow open iPhone HEIC photos.
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "photo-sorter"
IMAGE_EXTENSIONS = set(
    ".jpg .jpeg .jpe .jfif .png .gif .bmp .tif .tiff .webp .heic .heif .hif .avif".split()
)

# --- Local model -----------------------------------------------------------

MODEL_URL = (
    "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/"
    "6b7c523703ae26e39be4b03774966f8571c7f523/"
)
MODEL_FILES = {  # path: SHA-256
    "onnx/vision_model_quantized.onnx": "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
    "onnx/text_model_quantized.onnx": "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
    "tokenizer.json": "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
}
PHOTOS_PER_DAY = 30  # analyzed evenly across the day; enough to tell its theme
# Neighbouring groups merge when the difference between them, which counts for more
# the more pictures they have, is below this. Lower gives more folders.
MAX_DIFFERENCE = 1.8
# How much a --between gap adds to the difference.
GAP_FACTOR = 1.6
# Different towns only merge when --max-splits forces it.
TOWN_PENALTY = 100

# Folder name: what the picture shows.
THEMES = {
    "beach": "a sandy beach by the sea",
    "sea": "the open sea and the coast",
    "boats": "boats or sailing",
    "lake": "a lake",
    "river": "a river or waterfall",
    "swimming": "people swimming in a pool or in water",
    "mountains": "mountains and hiking",
    "forest": "a forest",
    "countryside": "fields and countryside",
    "park": "a park with trees and grass",
    "garden": "a garden",
    "flowers": "flowers",
    "snow": "a snowy winter landscape",
    "skiing": "people skiing or snowboarding",
    "desert": "a desert",
    "sunset": "a sunset sky",
    "city": "city streets and buildings",
    "city-night": "a city at night with lights",
    "skyline": "a skyline with skyscrapers",
    "old-town": "old historic buildings in a town",
    "church": "a church or cathedral",
    "temple": "an asian temple or shrine",
    "castle": "a castle, palace or ruins",
    "monument": "a monument or statue",
    "museum": "an exhibit in a museum with an information sign",
    "market": "a market or shop",
    "restaurant": "people eating in a restaurant",
    "food": "a plate of food",
    "drinks": "drinks in a bar",
    "party": "a party with friends",
    "birthday": "a birthday cake and celebration",
    "wedding": "a wedding",
    "christmas": "a christmas tree and decorations",
    "graduation": "a graduation ceremony",
    "concert": "a concert on a stage",
    "festival": "an outdoor festival with a crowd",
    "fireworks": "fireworks",
    "sports": "a sports game",
    "gym": "a gym workout",
    "cycling": "bicycles and cycling",
    "running": "people running a race",
    "amusement-park": "an amusement park with rides",
    "camping": "camping with a tent",
    "zoo": "wild animals in a zoo or on safari",
    "birds": "birds",
    "dogs": "a dog",
    "cats": "a cat",
    "horses": "horses",
    "baby": "a baby",
    "children": "children playing",
    "family": "a family group photo",
    "friends": "a group of friends smiling",
    "portraits": "a portrait of a person",
    "selfies": "a selfie",
    "home": "a living room at home",
    "kitchen": "cooking in a kitchen",
    "renovation": "construction or renovation work",
    "office": "an office with desks and computers",
    "conference": "a presentation or lecture with slides",
    "classroom": "a classroom or university",
    "documents": "a document with text",
    "whiteboard": "a whiteboard with writing",
    "screenshots": "a screenshot of a phone app",
    "electronics": "electronics and gadgets",
    "cars": "a car",
    "motorcycles": "a motorcycle",
    "road-trip": "a road seen from a car",
    "train": "a train or railway station",
    "airplane": "an airplane or airport",
    "view-from-plane": "the view from an airplane window",
    "hotel": "a hotel room",
    "clothes": "clothes or shoes",
    "art": "a painting or drawing",
}


def sample(items, limit):
    """Pick at most limit items, spread evenly."""
    if len(items) <= limit:
        return list(items)
    return [items[i * len(items) // limit] for i in range(limit)]


def open_image(path, size):
    """Return an upright RGB image, decoded at a reduced size when possible."""
    with Image.open(path) as image:
        image.draft("RGB", (size, size))  # much faster for JPEG
        return ImageOps.exif_transpose(image).convert("RGB")


def model_file(name):
    """Return the local path of a model file, downloading it the first time."""
    path = CACHE / "clip" / name
    if path.exists():
        return str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading AI model file {path.name} (first run only) ...", flush=True)
    partial = path.with_name(path.name + ".part")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(MODEL_URL + name, timeout=60) as response:
            with open(partial, "wb") as file:
                while chunk := response.read(1 << 20):
                    digest.update(chunk)
                    file.write(chunk)
    except OSError as error:
        sys.exit(f"error: could not download the AI model: {error}")
    if digest.hexdigest() != MODEL_FILES[name]:
        partial.unlink()
        sys.exit(f"error: the downloaded {name} is damaged; please try again")
    os.replace(partial, path)
    return str(path)


class LocalModel:
    """CLIP: compares pictures with each other and with the THEMES texts."""

    def __init__(self):
        try:
            import numpy
            import onnxruntime
            from tokenizers import Tokenizer
        except ImportError as error:
            sys.exit(
                f"error: --ai local needs the Python package '{error.name}'; "
                "install requirements-ai.txt"
            )
        self.np = numpy
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1  # pictures are processed in parallel
        options.log_severity_level = 3

        def session(name):
            return onnxruntime.InferenceSession(
                model_file(name), options, providers=["CPUExecutionProvider"]
            )

        self.vision = session("onnx/vision_model_quantized.onnx")
        text = session("onnx/text_model_quantized.onnx")
        tokenizer = Tokenizer.from_file(model_file("tokenizer.json")).compile()
        self.themes = numpy.stack(
            [
                self.unit(
                    text.run(
                        ["text_embeds"],
                        {
                            "input_ids": numpy.array(
                                [tokenizer.encode(f"a photo of {prompt}").ids],
                                dtype=numpy.int64,
                            )
                        },
                    )[0][0]
                )
                for prompt in THEMES.values()
            ]
        )

    def unit(self, vector):
        return vector / (self.np.linalg.norm(vector) + 1e-9)

    def embed(self, path):
        """Return the picture as a vector, or None if it cannot be opened."""
        np = self.np
        try:
            image = ImageOps.fit(open_image(path, 224), (224, 224), Image.BICUBIC)
        except Exception as error:  # Pillow raises many kinds for damaged files
            print(f"warning: cannot analyze {path}: {error}", file=sys.stderr)
            return None
        pixels = np.asarray(image, dtype=np.float32) / 255
        pixels -= np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
        pixels /= np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
        batch = pixels.transpose(2, 0, 1)[None]
        return self.unit(self.vision.run(["image_embeds"], {"pixel_values": batch})[0][0])

    def theme_scores(self, vectors):
        """Return how well each theme fits the pictures, averaged over them."""
        logits = 100 * vectors @ self.themes.T
        logits = self.np.exp(logits - logits.max(axis=1, keepdims=True))
        return (logits / logits.sum(axis=1, keepdims=True)).mean(axis=0)


def local_groups(months, places, between, max_folders):
    model = LocalModel()
    np = model.np
    jobs = [
        (day, path)
        for days in months.values()
        for day, paths in days.items()
        for path in sample(paths, PHOTOS_PER_DAY)
    ]
    print(f"Analyzing {len(jobs)} pictures on this computer ...", flush=True)
    vectors = defaultdict(list)
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        results = pool.map(lambda job: model.embed(job[1]), jobs)
        for number, ((day, _), vector) in enumerate(zip(jobs, results), 1):
            if vector is not None:
                vectors[day].append(vector)
            if number % 500 == 0:
                print(f"  {number}/{len(jobs)} analyzed", flush=True)
    vectors = {day: np.stack(v) for day, v in vectors.items()}
    if not vectors:
        return {}
    # All photos look somewhat alike to CLIP; compare what differs from average.
    average = np.mean([v.mean(axis=0) for v in vectors.values()], axis=0)

    def center(group):
        return model.unit(
            np.concatenate([vectors[day] for day in group]).mean(axis=0) - average
        )

    def town(group):
        return Counter(places.get(day) for day in group).most_common(1)[0][0]

    def difference(a, b):
        """Ward's criterion: merging a tiny group into a neighbour costs little."""
        size_a, size_b = (sum(len(vectors[d]) for d in group) for group in (a, b))
        cost = (1 - float(center(a) @ center(b))) * math.sqrt(
            size_a * size_b / (size_a + size_b)
        )
        if (b[0] - a[-1]).days >= between:
            cost *= GAP_FACTOR
        if town(a) and town(b) and town(a) != town(b):
            cost += TOWN_PENALTY
        return cost

    # Something seen in most of the collection does not describe one folder well.
    names = list(THEMES)
    usual = np.mean([model.theme_scores(v) for v in vectors.values()], axis=0)

    result = {}
    for month, days in months.items():
        groups = [[day] for day in sorted(days) if day in vectors]
        if not groups:
            continue
        while len(groups) > 1:
            cost, i = min(
                (difference(groups[i - 1], groups[i]), i) for i in range(1, len(groups))
            )
            if len(groups) <= max_folders and cost > MAX_DIFFERENCE:
                break
            groups[i - 1] += groups.pop(i)
        used = set()
        result[month] = []
        for group in sorted(groups, key=lambda g: -sum(len(days[d]) for d in g)):
            scores = model.theme_scores(np.concatenate([vectors[d] for d in group]))
            first, second = np.argsort(usual - scores)[:2]
            theme = names[first]
            if theme in used:
                theme += "-" + names[second]
            used.add(theme)
            result[month].append((group, theme))
    return result


# --- Claude ----------------------------------------------------------------

CLAUDE_MODEL = "claude-opus-5-6"
PHOTOS_PER_MONTH = 40
UPLOAD_SIZE = 512  # longest side in pixels


def claude_groups(months, places, between, max_folders):
    try:
        import anthropic
        from pydantic import BaseModel
    except ImportError:
        sys.exit("error: --ai claude needs the Python package 'anthropic'")

    class Group(BaseModel):
        days: list[int]
        name: str

    class Groups(BaseModel):
        groups: list[Group]

    try:
        client = anthropic.Anthropic()
    except anthropic.AnthropicError as error:
        sys.exit(f"error: cannot use Claude: {error}")

    # Remember answers: rerunning is free and gives the same folder names.
    cache_file = CACHE / "claude.json"
    try:
        cache = json.loads(cache_file.read_text())
    except (OSError, ValueError):
        cache = {}

    def ask(month):
        days = months[month]
        # At least one picture per day, the rest where most pictures were taken.
        total = sum(map(len, days.values()))
        chosen = [
            (day, path)
            for day in sorted(days)
            for path in sample(
                days[day], max(1, PHOTOS_PER_MONTH * len(days[day]) // total)
            )
        ]
        stamps = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for _, p in chosen]
        key = hashlib.sha256(
            repr((CLAUDE_MODEL, stamps, between, max_folders)).encode()
        ).hexdigest()
        if key in cache:
            return key, cache[key]

        content = []
        for day, path in chosen:
            buffer = io.BytesIO()
            try:
                image = open_image(path, UPLOAD_SIZE)
                image.thumbnail((UPLOAD_SIZE, UPLOAD_SIZE))
                # A fresh copy holds pixels only: no position or other metadata.
                clean = Image.new("RGB", image.size)
                clean.paste(image)
                clean.save(buffer, "JPEG", quality=80)
            except Exception as error:
                print(f"warning: cannot analyze {path}: {error}", file=sys.stderr)
                continue
            place = f", {places[day]}" if places.get(day) else ""
            data = base64.standard_b64encode(buffer.getvalue()).decode()
            content += [
                {"type": "text", "text": f"Day {day.day}{place}:"},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": data},
                },
            ]
        if not content:
            return key, None
        content.append(
            {
                "type": "text",
                "text": f"These are sample photos from {month[0]}-{month[1]:02}, "
                "labelled with the day of the month. Sort the days into themed photo "
                f"folders: as few as describe the month well, never more than "
                f"{max_folders}. Prefer folders of consecutive days. Put every day in exactly one folder. Days that are "
                f"{between} or more days apart usually belong to different folders, "
                "unless they clearly show the same thing. Name each folder with 1 to "
                "3 lowercase English words joined by dashes, saying what the photos "
                "show, such as sailing-regatta. Leave out dates and place names, and "
                "make the names within the month different from each other.",
            }
        )
        try:
            response = client.beta.messages.parse(
                model=CLAUDE_MODEL,
                max_tokens=16000,
                output_config={"effort": "low"},
                output_format=Groups,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                messages=[{"role": "user", "content": content}],
            )
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as error:
            sys.exit(f"error: Claude refused the sign-in or API key: {error.message}")
        except TypeError as error:  # raised by the SDK when no credentials are found
            sys.exit(f"error: no Claude credentials; set ANTHROPIC_API_KEY ({error})")
        except (anthropic.AnthropicError, ValueError) as error:
            print(f"warning: no themes for {month}: {error}", file=sys.stderr)
            return key, None
        if response.stop_reason != "end_turn" or not response.parsed_output:
            print(f"warning: no themes for {month}: {response.stop_reason}", file=sys.stderr)
            return key, None
        answer = [[g.days, g.name] for g in response.parsed_output.groups]
        return key, answer

    print(
        f"Sending up to {PHOTOS_PER_MONTH} shrunken pictures for each of "
        f"{len(months)} months to Claude ({CLAUDE_MODEL}) ...",
        flush=True,
    )
    result = {}
    with ThreadPoolExecutor(4) as pool:
        for month, (key, answer) in zip(months, pool.map(ask, months)):
            if not answer:
                continue
            cache[key] = answer
            # Never trust the answer blindly: each day once, at most max_folders.
            left = {day.day: day for day in months[month]}
            groups = []
            for numbers, name in answer[:max_folders]:
                group = [left.pop(n) for n in numbers if n in left]
                if group:
                    groups.append((group, name))
            if groups:
                result[month] = groups
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(cache))
    return result


# --- Entry point -----------------------------------------------------------


def theme_groups(engine, months, places, between, max_folders):
    """Group days by theme.

    months maps (year, month) to {day: [files]}, places maps days to town names.
    Returns {(year, month): [([days], theme), ...]}. Days without pictures that can
    be analyzed are left out, and so are months where nothing could be analyzed.
    """
    pictures = {}
    for month, days in months.items():
        usable = {
            day: [p for p in paths if p.suffix.lower() in IMAGE_EXTENSIONS]
            for day, paths in days.items()
        }
        usable = {day: paths for day, paths in usable.items() if paths}
        if usable:
            pictures[month] = usable
    find = claude_groups if engine == "claude" else local_groups
    return find(pictures, places, between, max_folders) if pictures else {}
