"""UniDuplex: Single-Model Native-Audio Full-Duplex Embodied Agent."""

from __future__ import annotations

from uniduplex.audio_bridge import (
    AudioExpertLoRAWrapper,
    CTCAudioBridge,
    decode_wav_bytes,
)
from uniduplex.memory import (
    DEFAULT_S2_COLLAPSE_REPEAT_CYCLES,
    DEFAULT_S2_COLLAPSE_REPEAT_LOOK,
    DEFAULT_S2_MAX_VISUAL_FRAMES,
    DEFAULT_VISUAL_EVICTION_MARKER,
    TieredKVMemory,
    collapse_repeated_action_cycles,
    collapse_repeated_look_turns,
    evict_old_visual_frames,
)
from uniduplex.p_keyframe_head import KeyframeGateWrapper, ParallelKeyframeHead
from uniduplex.stateful_deltanet import (
    install_stateful_deltanet_patch,
    is_stateful_deltanet_patched,
    stateful_deltanet_context,
    uninstall_stateful_deltanet_patch,
)
from uniduplex.visual_delta import SpatialTop8VisualDelta

__all__ = [
    "AudioExpertLoRAWrapper",
    "CTCAudioBridge",
    "DEFAULT_S2_COLLAPSE_REPEAT_CYCLES",
    "DEFAULT_S2_COLLAPSE_REPEAT_LOOK",
    "DEFAULT_S2_MAX_VISUAL_FRAMES",
    "DEFAULT_VISUAL_EVICTION_MARKER",
    "KeyframeGateWrapper",
    "ParallelKeyframeHead",
    "SpatialTop8VisualDelta",
    "TieredKVMemory",
    "collapse_repeated_action_cycles",
    "collapse_repeated_look_turns",
    "decode_wav_bytes",
    "evict_old_visual_frames",
    "install_stateful_deltanet_patch",
    "is_stateful_deltanet_patched",
    "stateful_deltanet_context",
    "uninstall_stateful_deltanet_patch",
]

__version__ = "0.1.0"
