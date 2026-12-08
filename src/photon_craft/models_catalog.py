"""Model catalog, workflow definitions, and stem/parameter specs for Photon Craft.

Derived from iZotope Photon 2027.exe binary inspection (Deep mode).
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List


class WorkflowFamily(str, Enum):
    VOICE_ENHANCE = "voice_enhance"
    STEM_SEPARATION = "stem_separation"


@dataclass(frozen=True)
class StemSpec:
    id: str
    label: str
    color: str
    default_gain: float = 1.0


@dataclass(frozen=True)
class ParameterSpec:
    id: str
    label: str
    min_val: float
    max_val: float
    default_val: float
    unit: str = "%"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    family: WorkflowFamily
    description: str
    stems: List[StemSpec] = field(default_factory=list)
    parameters: List[ParameterSpec] = field(default_factory=list)


# Exact stem palette extracted from iZotope Photon 2027.exe .rdata (0x140a0b8c0)
STEM_COLORS = [
    "#709c6d",  # Sage green
    "#5098e8",  # Cerulean blue
    "#d9904a",  # Warm amber
    "#738cf2",  # Periwinkle
    "#acb64d",  # Olive gold
    "#6abb66",  # Mint green
]


MODELS: List[ModelSpec] = [
    # --- Stem Separation Models ---
    ModelSpec(
        id="bs_roformer",
        name="BS-Roformer",
        family=WorkflowFamily.STEM_SEPARATION,
        description="High-precision 4-stem music separation (Vocals, Bass, Drums, Other)",
        stems=[
            StemSpec("vocals", "Vocals", STEM_COLORS[1]),
            StemSpec("bass", "Bass", STEM_COLORS[2]),
            StemSpec("drums", "Drums", STEM_COLORS[3]),
            StemSpec("other", "Other", STEM_COLORS[0]),
        ],
    ),
    ModelSpec(
        id="scnet",
        name="SCNet",
        family=WorkflowFamily.STEM_SEPARATION,
        description="Fast sparse-compression 4-stem separation (Vocals, Bass, Drums, Other)",
        stems=[
            StemSpec("vocals", "Vocals", STEM_COLORS[1]),
            StemSpec("bass", "Bass", STEM_COLORS[2]),
            StemSpec("drums", "Drums", STEM_COLORS[3]),
            StemSpec("other", "Other", STEM_COLORS[0]),
        ],
    ),
    ModelSpec(
        id="music4_hq",
        name="Music 4 HQ",
        family=WorkflowFamily.STEM_SEPARATION,
        description="High-quality 4-stem music separation (Voice, Bass, Drums, Other)",
        stems=[
            StemSpec("voice", "Voice", STEM_COLORS[1]),
            StemSpec("bass", "Bass", STEM_COLORS[2]),
            StemSpec("drums", "Drums", STEM_COLORS[3]),
            StemSpec("other", "Other", STEM_COLORS[0]),
        ],
    ),
    ModelSpec(
        id="bandit_v2",
        name="Bandit v2",
        family=WorkflowFamily.STEM_SEPARATION,
        description="3-stem broadcast/post separation (Voice, Music, Effects)",
        stems=[
            StemSpec("voice", "Voice", STEM_COLORS[1]),
            StemSpec("music", "Music", STEM_COLORS[0]),
            StemSpec("effects", "Effects", STEM_COLORS[2]),
        ],
    ),
    ModelSpec(
        id="voice_separator_2",
        name="Voice Separator 2",
        family=WorkflowFamily.STEM_SEPARATION,
        description="2-stem dialogue/vocal isolation (Voice, Music)",
        stems=[
            StemSpec("voice", "Voice", STEM_COLORS[1]),
            StemSpec("music", "Music", STEM_COLORS[0]),
        ],
    ),
    ModelSpec(
        id="drumsep",
        name="Drumsep",
        family=WorkflowFamily.STEM_SEPARATION,
        description="5-stem drum kit separation (Kick, Snare, Toms, Hi-Hat, Cymbals)",
        stems=[
            StemSpec("kick", "Kick", STEM_COLORS[2]),
            StemSpec("snare", "Snare", STEM_COLORS[1]),
            StemSpec("toms", "Toms", STEM_COLORS[3]),
            StemSpec("hihat", "Hi-Hat", STEM_COLORS[4]),
            StemSpec("cymbals", "Cymbals", STEM_COLORS[5]),
        ],
    ),
    # --- Voice Enhance / Restore Models ---
    ModelSpec(
        id="voice_enhance",
        name="Voice Enhance",
        family=WorkflowFamily.VOICE_ENHANCE,
        description="Clean dialogue enhancement with phase & mic tone shaping",
        stems=[
            StemSpec("mic", "Mic", STEM_COLORS[1]),
            StemSpec("room", "Room", STEM_COLORS[2], default_gain=0.15),
            StemSpec("noise", "Noise", STEM_COLORS[3], default_gain=0.0),
        ],
        parameters=[
            ParameterSpec("strength", "Strength", 0.0, 100.0, 65.0, "%"),
            ParameterSpec("mic-tone", "Mic Tone", -100.0, 100.0, 0.0, "%"),
            ParameterSpec("phase", "Phase", 0.0, 100.0, 50.0, "%"),
            ParameterSpec("level", "Level", -24.0, 12.0, 0.0, "dB"),
        ],
    ),
    ModelSpec(
        id="voice_enhance_hq",
        name="Voice Enhance HQ",
        family=WorkflowFamily.VOICE_ENHANCE,
        description="High-quality voice restoration with room & noise removal",
        stems=[
            StemSpec("mic", "Mic", STEM_COLORS[1]),
            StemSpec("room", "Room", STEM_COLORS[2], default_gain=0.1),
            StemSpec("noise", "Noise", STEM_COLORS[3], default_gain=0.0),
        ],
        parameters=[
            ParameterSpec("strength", "Strength", 0.0, 100.0, 75.0, "%"),
            ParameterSpec("remove-room", "Remove Room", 0.0, 100.0, 60.0, "%"),
            ParameterSpec("remove-noise", "Remove Noise", 0.0, 100.0, 70.0, "%"),
            ParameterSpec("mic-tone", "Mic Tone", -100.0, 100.0, 10.0, "%"),
            ParameterSpec("level", "Level", -24.0, 12.0, 0.0, "dB"),
        ],
    ),
    ModelSpec(
        id="voice_restore_design",
        name="Voice Restore Design",
        family=WorkflowFamily.VOICE_ENHANCE,
        description="Full mic/room/noise stem control with Algorithm 2–3 blend",
        stems=[
            StemSpec("mic", "Mic", STEM_COLORS[1]),
            StemSpec("room", "Room", STEM_COLORS[2], default_gain=0.2),
            StemSpec("noise", "Noise", STEM_COLORS[3], default_gain=0.0),
        ],
        parameters=[
            ParameterSpec("algorithm-blend", "Algorithm 2–3", 0.0, 100.0, 50.0, "%"),
            ParameterSpec("remove-room", "Remove Room", 0.0, 100.0, 50.0, "%"),
            ParameterSpec("remove-noise", "Remove Noise", 0.0, 100.0, 60.0, "%"),
            ParameterSpec("mic-tone", "Mic Tone", -100.0, 100.0, 0.0, "%"),
            ParameterSpec("level", "Level", -24.0, 12.0, 0.0, "dB"),
        ],
    ),
]

MODELS_BY_ID = {m.id: m for m in MODELS}
