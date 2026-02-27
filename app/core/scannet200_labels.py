"""ScanNet200 label definitions: 200 class names, IDs, and RGB color palette.

This module provides the complete ScanNet200 label vocabulary used by the
PTv3 segmentation model. The 200 classes cover indoor semantic categories
with IDs that match the Pointcept/ScanNet200 training configuration.

References:
    - ScanNet200 benchmark: https://kaldir.vc.in.tum.de/scannet_benchmark/
    - Pointcept PTv3 config: Pointcept/PointTransformerV3
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# ScanNet200 class definitions
# ---------------------------------------------------------------------------
# Maps class index (0-199) to human-readable name.
# Order matches Pointcept's scannet200 training config.

CLASS_NAMES: list[str] = [
    "wall", "chair", "floor", "table", "door",
    "couch", "cabinet", "shelf", "desk", "office chair",
    "bed", "pillow", "sink", "picture", "window",
    "toilet", "bookshelf", "monitor", "curtain", "book",
    "armchair", "coffee table", "box", "refrigerator", "lamp",
    "kitchen cabinet", "towel", "clothes", "tv", "nightstand",
    "counter", "dresser", "stool", "cushion", "plant",
    "ceiling", "bathtub", "end table", "dining table", "keyboard",
    "bag", "backpack", "toilet paper", "printer", "tv stand",
    "whiteboard", "blanket", "shower curtain", "trash can", "closet",
    "stairs", "microwave", "stove", "shoe", "computer tower",
    "bottle", "bin", "ottoman", "bench", "board",
    "washing machine", "mirror", "copier", "basket", "sofa chair",
    "file cabinet", "fan", "laptop", "shower", "paper",
    "person", "paper towel dispenser", "oven", "blinds", "rack",
    "plate", "blackboard", "piano", "suitcase", "rail",
    "radiator", "recycling bin", "container", "wardrobe", "soap dispenser",
    "telephone", "bucket", "clock", "stand", "light",
    "laundry basket", "pipe", "clothes dryer", "guitar", "toilet paper holder",
    "seat", "speaker", "column", "bicycle", "ladder",
    "bathroom stall", "shower wall", "cup", "jacket", "storage bin",
    "coffee maker", "dishwasher", "paper towel roll", "machine", "mat",
    "windowsill", "bar", "toaster", "bulletin board", "ironing board",
    "fireplace", "soap dish", "kitchen counter", "doorframe", "toilet paper dispenser",
    "mini fridge", "fire extinguisher", "ball", "hat", "shower curtain rod",
    "water cooler", "paper cutter", "tray", "shower door", "pillar",
    "ledge", "toaster oven", "mouse", "toilet seat cover", "furniture",
    "cart", "storage container", "scale", "tissue box", "light switch",
    "crate", "power outlet", "decoration", "sign", "projector",
    "closet door", "vacuum cleaner", "candle", "plunger", "stuffed animal",
    "headphones", "dish rack", "broom", "guitar case", "range hood",
    "dustpan", "hair dryer", "water bottle", "handicap bar", "purse",
    "vent", "shower floor", "water pitcher", "mailbox", "bowl",
    "paper bag", "alarm clock", "music stand", "projector screen", "divider",
    "laundry detergent", "bathroom counter", "object", "bathroom vanity", "closet wall",
    "laundry hamper", "bathroom stall door", "ceiling light", "trash bin", "dumbbell",
    "stair rail", "tube", "bathroom cabinet", "cd case", "closet rod",
    "coffee kettle", "structure", "shower head", "keyboard piano", "case of water bottles",
    "coat rack", "storage organizer", "folded chair", "fire alarm", "power strip",
    "calendar", "poster", "potted plant", "luggage", "mattress",
]

# Number of classes.
NUM_CLASSES: int = 200

# Valid class IDs (0-indexed).
VALID_IDS: list[int] = list(range(NUM_CLASSES))

# ---------------------------------------------------------------------------
# RGB color palette (200 distinct colors)
# ---------------------------------------------------------------------------
# Generated to be visually distinct. First ~40 are hand-tuned for common
# indoor classes; remaining are algorithmically spaced in HSV.

CLASS_COLORS: list[tuple[int, int, int]] = [
    (174, 199, 232),  # 0: wall
    (196, 156, 148),  # 1: chair
    (152, 223, 138),  # 2: floor
    (247, 182, 210),  # 3: table
    (255, 152, 150),  # 4: door
    (219, 219, 141),  # 5: couch
    (44, 160, 44),    # 6: cabinet
    (255, 127, 14),   # 7: shelf
    (199, 199, 199),  # 8: desk
    (158, 218, 229),  # 9: office chair
    (158, 218, 229),  # 10: bed
    (188, 189, 34),   # 11: pillow
    (255, 215, 0),    # 12: sink
    (140, 86, 75),    # 13: picture
    (197, 176, 213),  # 14: window
    (31, 119, 180),   # 15: toilet
    (255, 127, 14),   # 16: bookshelf
    (148, 103, 189),  # 17: monitor
    (23, 190, 207),   # 18: curtain
    (214, 39, 40),    # 19: book
    (227, 119, 194),  # 20: armchair
    (247, 182, 210),  # 21: coffee table
    (127, 127, 127),  # 22: box
    (255, 69, 0),     # 23: refrigerator
    (255, 255, 0),    # 24: lamp
    (44, 160, 44),    # 25: kitchen cabinet
    (152, 223, 138),  # 26: towel
    (227, 119, 194),  # 27: clothes
    (148, 103, 189),  # 28: tv
    (196, 156, 148),  # 29: nightstand
    (128, 0, 128),    # 30: counter
    (199, 199, 199),  # 31: dresser
    (188, 189, 34),   # 32: stool
    (219, 219, 141),  # 33: cushion
    (77, 175, 74),    # 34: plant
    (255, 187, 120),  # 35: ceiling
    (0, 191, 255),    # 36: bathtub
    (247, 182, 210),  # 37: end table
    (247, 182, 210),  # 38: dining table
    (148, 103, 189),  # 39: keyboard
]

# Generate remaining colors algorithmically (40-199) using evenly-spaced hues.
def _generate_remaining_colors() -> None:
    """Fill CLASS_COLORS from index 40 to 199 with distinct HSV-spaced colors."""
    import colorsys
    n_remaining = NUM_CLASSES - len(CLASS_COLORS)
    for i in range(n_remaining):
        hue = (i * 0.618033988749895) % 1.0  # golden ratio for max separation
        sat = 0.65 + (i % 3) * 0.15
        val = 0.75 + (i % 4) * 0.06
        r, g, b = colorsys.hsv_to_rgb(hue, min(sat, 1.0), min(val, 1.0))
        CLASS_COLORS.append((int(r * 255), int(g * 255), int(b * 255)))

_generate_remaining_colors()
assert len(CLASS_COLORS) == NUM_CLASSES


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_label_name(idx: int) -> str:
    """Return the human-readable class name for a given class index.

    Returns "unknown" for out-of-range indices.
    """
    if 0 <= idx < NUM_CLASSES:
        return CLASS_NAMES[idx]
    return "unknown"


def get_label_color(idx: int) -> tuple[int, int, int]:
    """Return the RGB color tuple for a given class index.

    Returns (128, 128, 128) grey for out-of-range or unlabelled (-1) indices.
    """
    if 0 <= idx < NUM_CLASSES:
        return CLASS_COLORS[idx]
    return (128, 128, 128)


def get_all_label_names() -> list[str]:
    """Return the full list of 200 ScanNet200 class names."""
    return list(CLASS_NAMES)


def get_all_label_colors() -> list[tuple[int, int, int]]:
    """Return the full list of 200 RGB color tuples."""
    return list(CLASS_COLORS)


def get_color_palette_array() -> np.ndarray:
    """Return colors as an (N, 3) uint8 numpy array for vectorised use."""
    return np.array(CLASS_COLORS, dtype=np.uint8)
