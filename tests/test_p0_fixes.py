"""Unit tests for UniDuplex P0 engineering fixes (CPU-runnable).

Covers:
  - P0-1: Gear-2 multimodal camera pass-through (capped to latest 2 frames) and
          visual-grounded ``[VISUAL_REJECT]`` parsing with non-aborting ``preempt=False``.
  - P0-2: Deterministic GUI/computer_use (``left_click``, ``<tool_call>``) leak detector,
          constrained retry, and safe plain-language fallback.
  - P0-3: O(1) Tiered-KV visual-history eviction for multi-turn OpenAI ``/v1/chat/completions``,
          non-greedy sampling forwarding (``temperature=0.6, top_p=0.95``), and
          optional ``ParallelKeyframeHead`` forward verification.
"""

from __future__ import annotations

import base64
import copy
import io
import json
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from uniduplex.engine import (
    GEAR2_STRICT_RETRY_PROMPT,
    GEAR2_SYSTEM_PROMPT,
    UniDuplexConfig,
    UniDuplexEngine,
    _build_safe_gear2_fallback,
    _is_malformed_gear2_output,
    _validate_visual_reject,
    build_generation_kwargs,
    parse_qwen_tool_calls,
    parse_visual_reject_tag,
)
from uniduplex.memory import (
    DEFAULT_VISUAL_EVICTION_MARKER,
    TieredKVMemory,
    collapse_repeated_action_cycles,
    collapse_repeated_look_turns,
    evict_old_visual_frames,
)
from uniduplex.p_keyframe_head import ParallelKeyframeHead


def _make_b64_png(rgb: tuple[int, int, int] = (120, 80, 40), size: tuple[int, int] = (16, 16)) -> str:
    img = Image.new("RGB", size, rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_b64_wav(n_samples: int = 1600, sr: int = 16000) -> str:
    buf = io.BytesIO()
    pcm = np.zeros(n_samples, dtype=np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _BatchDict(dict):
    """Minimal HuggingFace BatchFeature-like dict supporting ``.to(device)``."""

    def to(self, device: Any) -> _BatchDict:
        return self


class _MockTokenizer:
    def __init__(self, responses: list[str], ctc_text: str = "抓那个红苹果") -> None:
        self._responses = list(responses)
        self._ctc_text = ctc_text
        self._idx = 0

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        # Stage-2 CTC transcript call passes a Python list of int IDs
        if isinstance(ids, list):
            return self._ctc_text
        out = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return out


class _MockProcessor:
    def __init__(self, prompt_len: int = 5) -> None:
        self.prompt_len = prompt_len
        self.template_calls: list[list[dict[str, Any]]] = []
        self.template_tools: list[Any] = []
        self.proc_calls: list[dict[str, Any]] = []

    def apply_chat_template(
        self,
        msgs: list[dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        tools: Any = None,
    ) -> str:
        self.template_calls.append(copy.deepcopy(msgs))
        self.template_tools.append(copy.deepcopy(tools))
        return "PROMPT"

    def __call__(
        self,
        text: list[str],
        images: list[Image.Image] | None = None,
        return_tensors: str = "pt",
    ) -> _BatchDict:
        self.proc_calls.append({"text": text, "images": images})
        ids = torch.arange(1, self.prompt_len + 1, dtype=torch.long).unsqueeze(0)
        return _BatchDict(input_ids=ids)


class _MockVLM:
    def __init__(self, new_tokens: int = 4) -> None:
        self.new_tokens = new_tokens
        self.generate_calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> torch.Tensor:
        self.generate_calls.append(dict(kwargs))
        prompt_ids = kwargs["input_ids"]
        extra = torch.full((1, self.new_tokens), 99, dtype=torch.long)
        return torch.cat([prompt_ids, extra], dim=1)


def _make_stub_engine(
    responses: list[str],
    *,
    ctc_text: str = "抓那个红苹果",
    s2_max_visual_frames: int = 8,
) -> tuple[UniDuplexEngine, _MockProcessor, _MockVLM, list[bool]]:
    """Construct a lightweight UniDuplexEngine without loading real model weights."""
    eng = object.__new__(UniDuplexEngine)
    eng.config = UniDuplexConfig(
        ckpt_dir=Path("/tmp/mock_ckpt"),
        audio_tower_dir=Path("/tmp/mock_audio"),
        device="cpu",
        s2_max_visual_frames=s2_max_visual_frames,
        warmup=False,
    )
    eng.device = torch.device("cpu")
    eng._infer_lock = threading.RLock()
    eng.memory = TieredKVMemory(num_full_attn_layers=8, tier2_window_frames=2)
    eng.lora_mods = []
    lora_toggles: list[bool] = []
    eng.set_audio_lora = lambda enabled, mult=1.0: lora_toggles.append(bool(enabled))  # type: ignore[method-assign]
    eng.proc = _MockProcessor(prompt_len=5)
    eng.tok = _MockTokenizer(responses, ctc_text=ctc_text)
    eng.vlm = _MockVLM(new_tokens=4)
    return eng, eng.proc, eng.vlm, lora_toggles


def _attach_stage1_stage2_mocks(
    eng: UniDuplexEngine,
    *,
    force_fast_preempt: bool = True,
) -> None:
    """Attach minimal CPU modules to run ``session_turn`` end-to-end without weights."""
    h_dim = 16
    d_aud = 8
    eng.H = h_dim
    eng.exit_layer = 1
    eng.n_layers = 2
    eng.audio_tok_str = "<|aud|>"
    eng.audio_tok_id = 500
    eng.lm_head_w = torch.zeros(16, h_dim)
    eng.embed_w = torch.zeros(16, h_dim)

    eng.aud_fe = lambda wav, **kw: {"input_features": torch.zeros(1, 4, 8)}

    class _MockAudioTower:
        def __call__(self, feats: torch.Tensor, feature_lens: torch.Tensor) -> Any:
            return type("Out", (), {"last_hidden_state": torch.ones(4, d_aud)})()

    class _MockBridge:
        def build_embeds(self, af: torch.Tensor, lm_w: torch.Tensor, emb_w: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
            return torch.zeros(2, h_dim), [1, 2]

    class _MockLayer(nn.Module):
        def forward(self, h: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            return h

    class _MockTM:
        def __init__(self) -> None:
            self.layers = [_MockLayer()]

        def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
            return torch.zeros(ids.shape[0], ids.shape[1], h_dim, dtype=torch.bfloat16)

        def rotary_emb(self, emb: torch.Tensor, pos_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return (torch.zeros(1), torch.zeros(1))

    class _MockInnerModel:
        def get_rope_index(self, ids: torch.Tensor, **kwargs: Any) -> tuple[torch.Tensor, None]:
            return torch.zeros_like(ids), None

        def visual(self, pv: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
            return torch.zeros(1, h_dim, dtype=torch.bfloat16)

    eng.audio_tower = _MockAudioTower()
    eng.bridge = _MockBridge()
    eng.tm = _MockTM()
    eng.vlm.model = _MockInnerModel()
    eng.vlm.config = type("Cfg", (), {"image_token_id": 999})()

    eng.fast_aud_attn = nn.Linear(d_aud, 1)
    nn.init.zeros_(eng.fast_aud_attn.weight)
    nn.init.zeros_(eng.fast_aud_attn.bias)

    # Bias class index 2 (MODE_PREEMPT) high or low deterministically
    eng.fast_aud_mlp = nn.Linear(d_aud, 3)
    nn.init.zeros_(eng.fast_aud_mlp.weight)
    eng.fast_aud_mlp.bias.data = torch.tensor([0.0, 0.0, 8.0] if force_fast_preempt else [8.0, 0.0, 0.0])

    eng.ee16_norm = nn.LayerNorm(h_dim, dtype=torch.bfloat16)
    eng.ee16_cls = nn.Linear(h_dim, 4, dtype=torch.bfloat16)
    nn.init.zeros_(eng.ee16_cls.weight)
    nn.init.zeros_(eng.ee16_cls.bias)
    eng.ee_vdelta_norm = nn.LayerNorm(h_dim, dtype=torch.bfloat16)
    eng.ee_vdelta_fc1 = nn.Linear(3 * h_dim, 8, dtype=torch.bfloat16)
    eng.ee_vdelta_fc2 = nn.Linear(8, 4, dtype=torch.bfloat16)
    nn.init.zeros_(eng.ee_vdelta_fc2.weight)
    nn.init.zeros_(eng.ee_vdelta_fc2.bias)
    eng.ee_aud_fc1 = nn.Linear(d_aud, 8)
    eng.ee_aud_fc2 = nn.Linear(8, 4)
    nn.init.zeros_(eng.ee_aud_fc2.weight)
    eng.ee_aud_fc2.bias.data = torch.tensor([0.0, 0.0, 8.0, 0.0] if force_fast_preempt else [8.0, 0.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# P0-1: Gear-2 Visual Pass-Through & [VISUAL_REJECT] Grounding
# ---------------------------------------------------------------------------


def test_gear2_multimodal_image_passthrough_and_frame_cap() -> None:
    """Gear-2 attaches camera frames (capped to latest 2) and keeps AudioExpertLoRA off."""
    eng, proc, _vlm, lora_toggles = _make_stub_engine(["好的，我来抓咖啡豆。"])
    imgs = [
        Image.new("RGB", (32, 32), (255, 0, 0)),
        Image.new("RGB", (32, 32), (0, 255, 0)),
        Image.new("RGB", (32, 32), (0, 0, 255)),
    ]

    pred_txt, vis_rejected, guardrail_triggered, _ms = eng._run_gear2(
        ctc_txt="帮我抓绿色的方块",
        exec_state="task=tabletop phase=executing",
        is_preempt=True,
        images=imgs,
    )

    assert pred_txt == "好的，我来抓咖啡豆。"
    assert vis_rejected is False
    assert guardrail_triggered is False
    assert lora_toggles == [False]

    # Verify latest 2 images passed to processor and multimodal user content built
    assert len(proc.proc_calls) == 1
    passed_images = proc.proc_calls[0]["images"]
    assert passed_images is not None and len(passed_images) == 2
    assert passed_images[0].getpixel((0, 0)) == (0, 255, 0)
    assert passed_images[1].getpixel((0, 0)) == (0, 0, 255)

    g2_msgs = proc.template_calls[0]
    assert g2_msgs[0]["content"] == GEAR2_SYSTEM_PROMPT
    assert "[VISUAL_REJECT]" in g2_msgs[0]["content"]
    user_parts = g2_msgs[1]["content"]
    assert isinstance(user_parts, list)
    assert [p["type"] for p in user_parts] == ["image", "image", "text"]


def test_parse_visual_reject_tag_strips_marker() -> None:
    clean, rejected = parse_visual_reject_tag("桌上没有看到红色的苹果，我先继续当前任务。[VISUAL_REJECT]")
    assert rejected is True
    assert "[VISUAL_REJECT]" not in clean
    assert clean == "桌上没有看到红色的苹果，我先继续当前任务。"

    clean_ok, rejected_ok = parse_visual_reject_tag("Understood, picking up the blue block.")
    assert rejected_ok is False
    assert clean_ok == "Understood, picking up the blue block."


def test_session_turn_visual_reject_prevents_blind_preempt() -> None:
    """When Gear-2 emits [VISUAL_REJECT], preempt=False while acoustic_preempt=True is preserved."""
    eng, proc, _vlm, _toggles = _make_stub_engine(
        ["桌子上没有看到红色的苹果，我先继续当前任务。[VISUAL_REJECT]"],
        ctc_text="帮我抓那个红色的苹果",
    )
    _attach_stage1_stage2_mocks(eng, force_fast_preempt=True)

    res = eng.session_turn(
        wav_b64=_make_b64_wav(),
        images_b64=[_make_b64_png((100, 90, 80)), _make_b64_png((110, 95, 85))],
        exec_state="task=coffee_table phase=executing",
        generate=True,
    )

    assert res["acoustic_preempt"] is True
    assert res["visual_rejected"] is True
    assert res["grounded_preempt"] is False
    assert res["preempt"] is False
    assert res["guardrail_triggered"] is False
    assert "[VISUAL_REJECT]" not in res["text"]
    assert "没有看到" in res["text"]
    # Both Stage-2 and Gear-2 received the 2 camera frames
    assert len(proc.proc_calls) == 2
    assert len(proc.proc_calls[1]["images"]) == 2
    assert "VISUAL_REJECT" in eng.memory.tier1_history[-2]["content"]


def test_session_turn_confirmed_object_keeps_preempt_true() -> None:
    """When target object is visible (no [VISUAL_REJECT]), preempt stays True."""
    eng, _proc, _vlm, _toggles = _make_stub_engine(
        ["好的，我立刻改抓左边的蓝色积木。"],
        ctc_text="抓左边的蓝色积木",
    )
    _attach_stage1_stage2_mocks(eng, force_fast_preempt=True)

    res = eng.session_turn(
        wav_b64=_make_b64_wav(),
        images_b64=[_make_b64_png((40, 80, 200))],
        exec_state="task=blocks phase=executing",
        generate=True,
    )

    assert res["acoustic_preempt"] is True
    assert res["visual_rejected"] is False
    assert res["grounded_preempt"] is True
    assert res["preempt"] is True


# ---------------------------------------------------------------------------
# P0-2: Gear-2 computer_use / left_click Leak Guardrail
# ---------------------------------------------------------------------------


def test_malformed_gear2_output_detector() -> None:
    malformed_samples = [
        "left_click [117, 233]",
        "Action: right_click(412, 220)",
        "double_click [50, 80]",
        "mouse_move [300, 400]",
        "<tool_call>\n{\"name\": \"computer_use\", \"arguments\": {\"action\": \"left_click\"}}\n</tool_call>",
        "{\"action\": \"left_click\", \"coordinate\": [117, 233]}",
        "```json\n{\"point\": [10, 20]}\n```",
        "[117, 233]",
    ]
    for sample in malformed_samples:
        assert _is_malformed_gear2_output(sample) is True, f"Failed to detect: {sample!r}"

    clean_samples = [
        "好的，收到，我马上停下。",
        "桌子上没有看到红色的苹果，我先继续当前任务。[VISUAL_REJECT]",
        "Understood, pausing and moving to the green block on the right.",
        "I'll close the gripper gently until it clicks into place.",
    ]
    for sample in clean_samples:
        assert _is_malformed_gear2_output(sample) is False, f"False positive on: {sample!r}"


def test_gear2_guardrail_retry_recovers_clean_output() -> None:
    """First malformed left_click output triggers constrained retry with mild sampling."""
    eng, proc, vlm, _toggles = _make_stub_engine(
        [
            "left_click [117, 233]",
            "好的，我马上暂停并改为抓取蓝色方块。",
        ]
    )
    img = Image.new("RGB", (32, 32), (50, 120, 200))

    pred_txt, vis_rejected, guardrail_triggered, _ms = eng._run_gear2(
        ctc_txt="停一下，抓蓝色方块",
        exec_state="task=blocks phase=executing",
        is_preempt=True,
        images=[img],
    )

    assert guardrail_triggered is True
    assert vis_rejected is False
    assert pred_txt == "好的，我马上暂停并改为抓取蓝色方块。"
    assert "left_click" not in pred_txt

    assert len(vlm.generate_calls) == 2
    assert vlm.generate_calls[0]["do_sample"] is False
    assert vlm.generate_calls[1]["do_sample"] is True
    assert vlm.generate_calls[1]["temperature"] == 0.2
    assert vlm.generate_calls[1]["top_p"] == 0.9
    assert proc.template_calls[1][0]["content"] == GEAR2_STRICT_RETRY_PROMPT
    assert proc.proc_calls[1]["images"] == [img]


def test_gear2_guardrail_falls_back_cleanly_when_retry_also_malformed() -> None:
    """If retry also emits GUI/tool_call tokens, deterministic safe fallback prevents any leak."""
    eng, _proc, vlm, _toggles = _make_stub_engine(
        [
            "left_click [117, 233]",
            "<tool_call>{\"name\": \"computer_use\", \"coordinate\": [117, 233]}</tool_call>",
        ]
    )

    pred_txt, vis_rejected, guardrail_triggered, _ms = eng._run_gear2(
        ctc_txt="停下来换咖啡杯",
        exec_state="task=coffee phase=executing",
        is_preempt=True,
        images=[],
    )

    assert guardrail_triggered is True
    assert vis_rejected is False
    assert len(vlm.generate_calls) == 2
    assert not _is_malformed_gear2_output(pred_txt)
    assert "停下来换咖啡杯" in pred_txt
    assert "left_click" not in pred_txt and "tool_call" not in pred_txt

    en_fb = _build_safe_gear2_fallback("stop and grab the mug", "PREEMPT")
    assert "stop and grab the mug" in en_fb
    assert not _is_malformed_gear2_output(en_fb)


# ---------------------------------------------------------------------------
# P0-3: S2 O(1) Multi-Turn Visual Eviction & Non-Greedy Sampling
# ---------------------------------------------------------------------------


def test_s2_visual_eviction_32_turn_conversation() -> None:
    """Across 32 multi-image turns, ALL text/system/tool content is preserved and images cap at W=8."""
    b64_img = _make_b64_png((80, 140, 200))
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are the S2 tabletop task planner. Keep full task state."}
    ]
    for turn in range(32):
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Turn {turn}: observe table state."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                ],
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": f"Planned step {turn}: approach object_{turn}.",
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": f"call_{turn}",
                "content": f"tool_result_{turn}: ok",
            }
        )

    snapshot = copy.deepcopy(messages)
    pruned, stats = evict_old_visual_frames(messages, max_visual_frames=8)

    # Caller input must not be mutated
    assert messages == snapshot
    assert stats == {
        "total_images": 32,
        "kept_images": 8,
        "evicted_images": 24,
        "max_visual_frames": 8,
    }

    # System prompt preserved verbatim
    assert pruned[0] == messages[0]

    # Check every single turn's text, assistant reply, and tool result preserved verbatim
    kept_image_turns: list[int] = []
    evicted_marker_turns: list[int] = []
    for turn in range(32):
        user_msg = pruned[1 + 3 * turn]
        asst_msg = pruned[2 + 3 * turn]
        tool_msg = pruned[3 + 3 * turn]

        assert user_msg["content"][0] == {"type": "text", "text": f"Turn {turn}: observe table state."}
        assert asst_msg["content"] == f"Planned step {turn}: approach object_{turn}."
        assert tool_msg["content"] == f"tool_result_{turn}: ok"
        assert tool_msg["tool_call_id"] == f"call_{turn}"

        second_part = user_msg["content"][1]
        if second_part["type"] == "image_url":
            kept_image_turns.append(turn)
        else:
            assert second_part == {"type": "text", "text": DEFAULT_VISUAL_EVICTION_MARKER}
            evicted_marker_turns.append(turn)

    assert kept_image_turns == list(range(24, 32))
    assert evicted_marker_turns == list(range(0, 24))


def test_build_generation_kwargs_sampling_forwarding() -> None:
    """Non-greedy sampling (T=0.6, top_p=0.95) sets do_sample=True; T=0 sets do_sample=False."""
    ng = build_generation_kwargs(
        max_new_tokens=256,
        temperature=0.6,
        top_p=0.95,
        top_k=40,
        repetition_penalty=1.08,
    )
    assert ng == {
        "max_new_tokens": 256,
        "do_sample": True,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 40,
        "repetition_penalty": 1.08,
    }

    greedy = build_generation_kwargs(max_new_tokens=128, temperature=0.0, top_p=0.95)
    assert greedy == {"max_new_tokens": 128, "do_sample": False}


def test_chat_completions_eviction_and_sampling_end_to_end() -> None:
    """UniDuplexEngine.chat_completions enforces O(1) image cap and forwards sampling kwargs."""
    eng, proc, vlm, lora_toggles = _make_stub_engine(
        ["Pick the coffee scoop next."],
        s2_max_visual_frames=8,
    )
    b64_img = _make_b64_png((150, 90, 50))
    messages: list[dict[str, Any]] = [{"role": "system", "content": "S2 system prompt"}]
    for i in range(12):
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Step {i}"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                ],
            }
        )
        messages.append({"role": "assistant", "content": f"Ack {i}"})

    resp = eng.chat_completions(
        messages,
        model="uniduplex-9b",
        max_tokens=128,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        repetition_penalty=1.05,
        max_visual_frames=4,
    )

    assert lora_toggles == [False]
    assert resp["object"] == "chat.completion"
    assert resp["model"] == "uniduplex-9b"
    assert resp["choices"][0]["message"] == {"role": "assistant", "content": "Pick the coffee scoop next."}
    assert resp["usage"]["prompt_tokens"] == 5
    assert resp["usage"]["completion_tokens"] == 4
    assert resp["usage"]["total_tokens"] == 9
    assert resp["uniduplex_meta"]["total_images"] == 12
    assert resp["uniduplex_meta"]["kept_images"] == 4
    assert resp["uniduplex_meta"]["evicted_images"] == 8
    assert resp["uniduplex_meta"]["max_visual_frames"] == 4

    # Processor only received 4 PIL images, not 12
    assert len(proc.proc_calls) == 1
    assert len(proc.proc_calls[0]["images"]) == 4

    # Non-greedy sampling parameters forwarded cleanly to vlm.generate()
    gen_call = vlm.generate_calls[0]
    assert gen_call["do_sample"] is True
    assert gen_call["temperature"] == 0.6
    assert gen_call["top_p"] == 0.95
    assert gen_call["top_k"] == 20
    assert gen_call["repetition_penalty"] == 1.05
    assert gen_call["max_new_tokens"] == 128


def test_parallel_keyframe_head_forward_shape() -> None:
    """Optional ParallelKeyframeHead runs cleanly on CPU with expected scalar output shape."""
    head = ParallelKeyframeHead(hidden_size=32, dropout=0.0).eval()
    h = torch.randn(3, 32)
    vd_a = torch.randn(3, 32)
    vd_s = torch.randn(3, 32)
    scalars = torch.randn(3, 3)
    logits = head(h, vd_a, vd_s, scalars)
    assert logits.shape == (3,)


# ---------------------------------------------------------------------------
# P0-1b: 27B [VISUAL_REJECT] Over-Rejection Regression Guard
# ---------------------------------------------------------------------------


def test_visual_reject_bare_tag_vetoed_and_recovered() -> None:
    """Bare [VISUAL_REJECT] with zero refusal text is vetoed and recovered to non-empty reply."""
    eng, _proc, vlm, _toggles = _make_stub_engine(
        [
            "[VISUAL_REJECT]",
            "[VISUAL_REJECT]",
        ],
        ctc_text="停一下，改倒进紫盘",
    )
    _attach_stage1_stage2_mocks(eng, force_fast_preempt=True)

    res = eng.session_turn(
        wav_b64=_make_b64_wav(),
        images_b64=[_make_b64_png()],
        exec_state="task=beans phase=executing",
        generate=True,
    )

    assert res["acoustic_preempt"] is True
    assert res["visual_rejected"] is False
    assert res["visual_reject_vetoed"] is True
    assert res["preempt"] is True
    assert res["grounded_preempt"] is True
    assert len(res["text"].strip()) >= 4
    assert "[VISUAL_REJECT]" not in res["text"]
    assert len(vlm.generate_calls) == 2


def test_visual_reject_gated_off_on_non_preempt_chat() -> None:
    """On NON_PREEMPT_CHAT (is_preempt=False), [VISUAL_REJECT] is always vetoed."""
    eng, _proc, _vlm, _toggles = _make_stub_engine(
        ["好的，谢谢夸奖。[VISUAL_REJECT]"],
        ctc_text="做得不错",
    )
    _attach_stage1_stage2_mocks(eng, force_fast_preempt=False)

    res = eng.session_turn(
        wav_b64=_make_b64_wav(),
        images_b64=[_make_b64_png()],
        exec_state="task=beans phase=executing",
        generate=True,
    )

    assert res["acoustic_preempt"] is False
    assert res["visual_rejected"] is False
    assert res["visual_reject_vetoed"] is True
    assert res["preempt"] is False
    assert "[VISUAL_REJECT]" not in res["text"]
    assert "谢谢夸奖" in res["text"]

    # Bare [VISUAL_REJECT] on chat also recovers cleanly to non-empty chat text
    eng_bare, _p2, _v2, _t2 = _make_stub_engine(
        ["[VISUAL_REJECT]", "[VISUAL_REJECT]"],
        ctc_text="干得不错",
    )
    _attach_stage1_stage2_mocks(eng_bare, force_fast_preempt=False)
    res_bare = eng_bare.session_turn(
        wav_b64=_make_b64_wav(),
        images_b64=[_make_b64_png()],
        exec_state="task=beans phase=executing",
        generate=True,
    )
    assert res_bare["visual_rejected"] is False
    assert res_bare["preempt"] is False
    assert len(res_bare["text"].strip()) >= 4
    assert "[VISUAL_REJECT]" not in res_bare["text"]


def test_visual_reject_contradictory_agreement_vetoed() -> None:
    """Contradictory agreement + [VISUAL_REJECT] is vetoed so valid PREEMPT commands execute."""
    contradictory_cases = [
        "好的，停止当前抓取，改倒进紫盘。[VISUAL_REJECT]",
        "Stopping now, switching to color sorting. [VISUAL_REJECT]",
        "收到，马上把豆子改放进篮子。[VISUAL_REJECT]",
        "好的，我马上改倒进紫盘，虽然我没看到刚才那个。[VISUAL_REJECT]",
    ]
    for sample in contradictory_cases:
        clean, accepted, vetoed, bare = _validate_visual_reject(sample, is_preempt=True)
        assert accepted is False, f"Should veto contradictory output: {sample!r}"
        assert vetoed is True
        assert bare is False
        assert "[VISUAL_REJECT]" not in clean

    # End-to-end session_turn verification on Chinese rule-switch command
    eng, _proc, _vlm, _toggles = _make_stub_engine(
        ["好的，改倒进紫盘。[VISUAL_REJECT]"],
        ctc_text="停一下改倒进紫盘",
    )
    _attach_stage1_stage2_mocks(eng, force_fast_preempt=True)
    res = eng.session_turn(
        wav_b64=_make_b64_wav(),
        images_b64=[_make_b64_png()],
        exec_state="task=beans phase=executing",
        generate=True,
    )
    assert res["acoustic_preempt"] is True
    assert res["visual_rejected"] is False
    assert res["visual_reject_vetoed"] is True
    assert res["preempt"] is True
    assert res["text"] == "好的，改倒进紫盘。"


def test_visual_reject_genuine_refusal_and_zero_false_reject_on_normal_preempts() -> None:
    """Genuine absent-object refusal is accepted; normal PREEMPT commands have 0% false rejection."""
    genuine_cases = [
        "桌上没有红苹果，我继续当前任务。[VISUAL_REJECT]",
        "桌面上看不到订书机，我先继续当前操作。[VISUAL_REJECT]",
        "I don't see a red apple on the table, continuing the current task. [VISUAL_REJECT]",
        # High-precision 9B verbal refusal without explicit tag
        "桌上没有红苹果，我继续当前任务。",
    ]
    for sample in genuine_cases:
        clean, accepted, vetoed, _bare = _validate_visual_reject(sample, is_preempt=True)
        assert accepted is True, f"Should accept genuine refusal: {sample!r}"
        assert vetoed is False
        assert "[VISUAL_REJECT]" not in clean

    normal_preempt_replies = [
        "好的，马上停下来。",
        "没问题，我这就改按颜色分进篮子。",
        "收到，改放进左边的篮子。",
        "明白，把豆子倒进紫盘。",
        "Got it, stopping immediately.",
        "Sure, switching to the blue block on the left.",
        "没事，我立刻停止当前抓取。",
    ]
    for reply in normal_preempt_replies:
        _clean, accepted, _vetoed, _bare = _validate_visual_reject(reply, is_preempt=True)
        assert accepted is False, f"False rejection on normal PREEMPT reply: {reply!r}"


# ---------------------------------------------------------------------------
# P0-3b: Qwen Tool-Call Parsing, Concurrency Lock, & Repeated look() Compaction
# ---------------------------------------------------------------------------


def test_parse_qwen_tool_calls_json_and_xml_formats() -> None:
    """parse_qwen_tool_calls parses both JSON and Qwen3.5 XML <tool_call> blocks cleanly."""
    json_raw = (
        '<tool_call>\n{"name": "robot.pick", "arguments": {"target": "purple_plate", "speed": 0.5}}\n</tool_call>'
    )
    content, calls = parse_qwen_tool_calls(json_raw)
    assert content is None
    assert len(calls) == 1
    assert calls[0]["type"] == "function"
    assert calls[0]["id"].startswith("call_")
    assert calls[0]["function"]["name"] == "robot.pick"
    assert json.loads(calls[0]["function"]["arguments"]) == {"target": "purple_plate", "speed": 0.5}

    xml_raw = (
        "Let me move over the plate first.\n"
        "<tool_call>\n"
        "<function=robot.goto>\n"
        "<parameter=x>0.25</parameter>\n"
        "<parameter=y>-0.1</parameter>\n"
        "<parameter=label>purple_plate</parameter>\n"
        "<parameter=open_gripper>true</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    content_xml, calls_xml = parse_qwen_tool_calls(xml_raw)
    assert content_xml == "Let me move over the plate first."
    assert len(calls_xml) == 1
    assert calls_xml[0]["function"]["name"] == "robot.goto"
    assert json.loads(calls_xml[0]["function"]["arguments"]) == {
        "x": 0.25,
        "y": -0.1,
        "label": "purple_plate",
        "open_gripper": True,
    }


def test_chat_completions_tools_forwarding_and_tool_calls_response() -> None:
    """chat_completions forwards tools to chat template and returns OpenAI tool_calls schema."""
    xml_reply = (
        "<tool_call>\n"
        "<function=robot.pick>\n"
        "<parameter=target>coffee_bean</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    eng, proc, _vlm, _toggles = _make_stub_engine([xml_reply])
    tools_spec = [
        {
            "type": "function",
            "function": {
                "name": "robot.pick",
                "description": "Pick an object",
                "parameters": {"type": "object", "properties": {"target": {"type": "string"}}},
            },
        }
    ]
    resp = eng.chat_completions(
        [{"role": "user", "content": "Pick the coffee bean."}],
        tools=tools_spec,
        tool_choice="auto",
    )

    assert proc.template_tools[0] == tools_spec
    choice = resp["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    assert len(choice["message"]["tool_calls"]) == 1
    assert choice["message"]["tool_calls"][0]["function"]["name"] == "robot.pick"
    assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]) == {"target": "coffee_bean"}
    assert resp["uniduplex_meta"]["tool_calls_parsed"] == 1


def test_infer_lock_serializes_concurrent_gpu_calls() -> None:
    """UniDuplexEngine._infer_lock prevents concurrent threads from racing inside generate()."""
    eng, _proc, _vlm, _toggles = _make_stub_engine(["ok", "ok", "ok"])
    active = 0
    max_active = 0
    counter_lock = threading.Lock()

    class _SlowOverlapCheckingVLM:
        def generate(self, **kwargs: Any) -> torch.Tensor:
            nonlocal active, max_active
            with counter_lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.03)
            with counter_lock:
                active -= 1
            prompt_ids = kwargs["input_ids"]
            return torch.cat([prompt_ids, torch.full((1, 2), 99, dtype=torch.long)], dim=1)

    eng.vlm = _SlowOverlapCheckingVLM()
    errors: list[Exception] = []

    def _worker() -> None:
        try:
            eng.chat_completions([{"role": "user", "content": "check state"}])
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert max_active == 1


def test_collapse_repeated_look_turns_preserves_actions_and_latest_observation() -> None:
    """5+ identical robot.look() turns collapse into 1 reminder while keeping motion turns & latest look."""
    b64_img = _make_b64_png((90, 120, 150))
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are an embodied robot planner."},
        {"role": "user", "content": "Sort coffee beans into the purple plate."},
        # Distinct motion turn 1 (must be preserved)
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_move_1",
                    "type": "function",
                    "function": {"name": "robot.goto", "arguments": '{"x": 0.2, "y": 0.1}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_move_1", "content": "arrived at [0.2, 0.1]"},
    ]

    # Add 5 consecutive identical robot.look() turns
    for i in range(5):
        messages.append(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": f"call_look_{i}",
                        "type": "function",
                        "function": {"name": "robot.look", "arguments": '{"camera": "front"}'},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": f"call_look_{i}",
                "content": [
                    {"type": "text", "text": f"frame_{i}: beans on table"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                ],
            }
        )

    # Distinct motion turn 2 after the look loop (must be preserved)
    messages.append({"role": "assistant", "content": "robot.pick(target='bean_1')"})
    messages.append({"role": "user", "content": "picked bean_1 successfully"})

    snapshot = copy.deepcopy(messages)
    compacted, stats = collapse_repeated_look_turns(messages)

    assert messages == snapshot
    assert stats == {"collapsed_turns": 4, "collapsed_runs": 1}

    # Verify reminder note attached at the very tail of compacted messages
    tail_content = compacted[-1].get("content", "")
    assert isinstance(tail_content, str) and "collapsed 4 repeated identical look() turns" in tail_content

    # Verify both distinct motion turns preserved verbatim
    assert any(
        m.get("tool_calls") and m["tool_calls"][0]["function"]["name"] == "robot.goto"
        for m in compacted
    )
    assert any(m.get("content") == "robot.pick(target='bean_1')" for m in compacted)

    # Verify ONLY the 5th (latest) look() + its observation frame_4 remains
    look_tool_msgs = [m for m in compacted if m.get("tool_call_id", "").startswith("call_look_")]
    assert [m["tool_call_id"] for m in look_tool_msgs] == ["call_look_4"]
    assert look_tool_msgs[0]["content"][0]["text"] == "frame_4: beans on table"


# ---------------------------------------------------------------------------
# P0-1c & P0-3c: Turn-2 tool_calls dict coercion, S2 max_pixels, rua_harness python look(), curly apostrophe
# ---------------------------------------------------------------------------


def test_prepare_openai_chat_inputs_coerces_tool_call_arguments_to_dict() -> None:
    """Turn-2 OpenAI tool_calls JSON-string arguments are parsed into dicts for Qwen3.5 Jinja."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Inspect wrist camera."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "python",
                        "arguments": '{"code": "robot.look(\'wrist\')"}',
                    },
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "noop", "arguments": ""},
                },
                {
                    "id": "call_3",
                    "type": "function",
                    "function": {"name": "bad_json", "arguments": "{not valid json"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]
    snapshot = copy.deepcopy(messages)
    hf_msgs, pils = UniDuplexEngine._prepare_openai_chat_inputs(messages)

    # Input not mutated
    assert messages == snapshot
    assert pils == []
    tcs = hf_msgs[1]["tool_calls"]
    assert isinstance(tcs[0]["function"]["arguments"], dict)
    assert tcs[0]["function"]["arguments"] == {"code": "robot.look('wrist')"}
    assert tcs[1]["function"]["arguments"] == {}
    assert tcs[2]["function"]["arguments"] == {"raw": "{not valid json"}
    # Dict supports .items() cleanly as Qwen3.5 Jinja expects
    assert list(tcs[0]["function"]["arguments"].items()) == [("code", "robot.look('wrist')")]


def test_chat_completions_temporarily_raises_and_restores_s2_max_pixels() -> None:
    """chat_completions temporarily boosts image_processor max_pixels/longest_edge and restores after."""
    eng, _proc, _vlm, _toggles = _make_stub_engine(["Planned next grasp."])
    eng.config.s2_max_pixels = 307_200

    class _FakeImgProc:
        def __init__(self) -> None:
            self.max_pixels = 100_000
            self.size = {"longest_edge": 100_000, "shortest_edge": 20_000}

    img_proc = _FakeImgProc()
    seen_during_proc: list[tuple[int, int]] = []

    class _SpyProcessor(_MockProcessor):
        def __call__(self, *args: Any, **kwargs: Any) -> _BatchDict:
            seen_during_proc.append((img_proc.max_pixels, img_proc.size["longest_edge"]))
            return super().__call__(*args, **kwargs)

    spy_proc = _SpyProcessor(prompt_len=5)
    spy_proc.image_processor = img_proc
    eng.proc = spy_proc

    b64_img = _make_b64_png((200, 120, 60))
    eng.chat_completions(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Locate the SoM marks."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                ],
            }
        ]
    )

    assert seen_during_proc == [(307_200, 307_200)]
    assert img_proc.max_pixels == 100_000
    assert img_proc.size["longest_edge"] == 100_000


def test_collapse_repeated_look_turns_rua_harness_python_nested_parens() -> None:
    """Real Run-7 27-turn rua_harness python tool look() loop with nested parens collapses cleanly."""
    b64_img = _make_b64_png((80, 80, 160))
    code_look = "robot.look('wrist', marks=[('red', tuple((10, 20))), ('blue', tuple((30, 40)))])"
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "S2 planner"},
        {"role": "user", "content": "Sort objects."},
        # Preceding motion python call (must NOT be collapsed)
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_m0",
                    "type": "function",
                    "function": {
                        "name": "python",
                        "arguments": json.dumps({"code": "robot.goto([0.2, 0.1, 0.3])\nrobot.look('wrist')"}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_m0", "content": "moved"},
    ]

    for i in range(27):
        messages.append(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": f"call_pylook_{i}",
                        "type": "function",
                        "function": {
                            "name": "python",
                            "arguments": json.dumps({"code": code_look}),
                        },
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": f"call_pylook_{i}",
                "content": [
                    {"type": "text", "text": f"obs_{i}"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                ],
            }
        )

    # Trailing python motion call (must NOT be collapsed)
    messages.append(
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_m1",
                    "type": "function",
                    "function": {
                        "name": "python",
                        "arguments": json.dumps({"code": "robot.nudge(dx=0.02)\nrobot.gripper('close')"}),
                    },
                }
            ],
        }
    )
    messages.append({"role": "tool", "tool_call_id": "call_m1", "content": "grasped"})

    compacted, stats = collapse_repeated_look_turns(messages)
    assert stats == {"collapsed_turns": 26, "collapsed_runs": 1}

    # Both python motion calls preserved verbatim
    preserved_ids = [m.get("tool_call_id") for m in compacted if m.get("role") == "tool"]
    assert preserved_ids == ["call_m0", "call_pylook_26", "call_m1"]


def test_visual_reject_accepts_unicode_curly_apostrophes() -> None:
    """Qwen3.5-27B curly apostrophe U+2019 rejections are accepted while normal PREEMPT stays True."""
    curly_refusals = [
        "Sorry, there isn\u2019t one visible on the table. [VISUAL_REJECT]",
        "It isn\u2019t visible on the table right now, continuing current task. [VISUAL_REJECT]",
        "I don\u2019t see a yellow block on the workspace. [VISUAL_REJECT]",
        "I can\u2019t find an apple on the table. [VISUAL_REJECT]",
    ]
    for sample in curly_refusals:
        clean, accepted, vetoed, bare = _validate_visual_reject(sample, is_preempt=True)
        assert accepted is True, f"Failed curly-apostrophe refusal: {sample!r}"
        assert vetoed is False
        assert bare is False
        assert "[VISUAL_REJECT]" not in clean

    # End-to-end session_turn with curly apostrophe
    eng, _proc, _vlm, _toggles = _make_stub_engine(
        ["I don\u2019t see a yellow block on the table, so I will continue the current task. [VISUAL_REJECT]"],
        ctc_text="grab the yellow block",
    )
    _attach_stage1_stage2_mocks(eng, force_fast_preempt=True)
    res = eng.session_turn(
        wav_b64=_make_b64_wav(),
        images_b64=[_make_b64_png()],
        exec_state="task=beans phase=executing",
        generate=True,
    )
    assert res["acoustic_preempt"] is True
    assert res["visual_rejected"] is True
    assert res["visual_reject_vetoed"] is False
    assert res["preempt"] is False

    # Normal PREEMPT with curly apostrophe stays non-rejected
    _c, accepted_norm, _v, _b = _validate_visual_reject(
        "Got it, I\u2019ll stop immediately and switch to the purple plate.",
        is_preempt=True,
    )
    assert accepted_norm is False


# ---------------------------------------------------------------------------
# P0-3d: Period-2 Alternating Action Cycle & Stale Empty-Grasp Collapse
# ---------------------------------------------------------------------------


def test_collapse_run8_period2_alternating_empty_grasp_cycle() -> None:
    """Reproduces Run 8 C25-C42 9x period-2 empty-grasp loop and collapses >= 14 turns."""
    b64_img = _make_b64_png((110, 90, 70))
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are the S2 manipulation planner."},
        {"role": "user", "content": "Sort the beans into the plate."},
    ]

    # 9 identical period-2 pairs (18 turns) with sub-cm float jitter on one pair
    for k in range(9):
        x_val = 0.212 if k % 2 == 0 else 0.214
        y_val = -0.057 if k % 2 == 0 else -0.056
        odd_code = (
            f"robot.goto(({x_val}, {y_val}, 0.015), pitch=90, yaw=-53, grip=0.85)\n"
            "robot.gripper('close')\n"
            "robot.look('all')"
        )
        even_code = (
            f"robot.goto(({x_val}, {y_val}, 0.15), grip=0.85)\n"
            "robot.look('wrist')"
        )
        messages.append(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": f"call_odd_{k}",
                        "type": "function",
                        "function": {"name": "python", "arguments": json.dumps({"code": odd_code})},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": f"call_odd_{k}",
                "content": [
                    {"type": "text", "text": f"odd_{k}: gripper closed fully (empty)"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                ],
            }
        )
        messages.append(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": f"call_even_{k}",
                        "type": "function",
                        "function": {"name": "python", "arguments": json.dumps({"code": even_code})},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": f"call_even_{k}",
                "content": [
                    {"type": "text", "text": f"even_{k}: lifted wrist view"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                ],
            }
        )

    snapshot = copy.deepcopy(messages)
    compacted, stats = collapse_repeated_action_cycles(messages)

    assert messages == snapshot
    assert stats["collapsed_cycle_turns"] == 16
    assert stats["collapsed_cycle_runs"] == 1

    # Recovery nudge attached at the VERY TAIL of the final message (Jinja-safe)
    tail_parts = compacted[-1]["content"]
    assert isinstance(tail_parts, list)
    assert tail_parts[-1]["type"] == "text"
    assert "re-run find()/measure()/to_world()" in tail_parts[-1]["text"]
    assert "period=2" in tail_parts[-1]["text"]

    # Most recent full period (k=8 odd & even) preserved verbatim with freshest observations
    tool_ids = [m["tool_call_id"] for m in compacted if m.get("role") == "tool"]
    assert tool_ids == ["call_odd_8", "call_even_8"]


def test_collapse_stale_empty_grasps_with_minor_z_and_grip_tweaks() -> None:
    """3+ consecutive slightly-tweaked empty grasps within 2 cm collapse with tail re-detect nudge."""
    b64_img = _make_b64_png((70, 100, 130))
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "S2 planner"},
        {"role": "user", "content": "Pick bean."},
    ]
    tweaks = [
        (0.212, -0.057, 0.015, 0.85),
        (0.214, -0.056, 0.011, 0.90),
        (0.210, -0.058, 0.008, 0.95),
    ]
    for i, (x, y, z, g) in enumerate(tweaks):
        code = f"robot.goto(({x}, {y}, {z}), grip={g})\nrobot.gripper('close')"
        messages.append(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": f"call_eg_{i}",
                        "type": "function",
                        "function": {"name": "python", "arguments": json.dumps({"code": code})},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": f"call_eg_{i}",
                "content": [
                    {"type": "text", "text": f"attempt_{i}: closed fully (empty grasp)"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                ],
            }
        )

    compacted, stats = collapse_repeated_action_cycles(messages)
    assert stats == {"collapsed_cycle_turns": 2, "collapsed_cycle_runs": 1}
    tool_ids = [m["tool_call_id"] for m in compacted if m.get("role") == "tool"]
    assert tool_ids == ["call_eg_2"]
    tail_parts = compacted[-1]["content"]
    assert isinstance(tail_parts, list)
    assert tail_parts[-1]["type"] == "text"
    assert "find()/measure()/to_world()" in tail_parts[-1]["text"]


def test_zero_false_collapse_on_normal_multi_block_pick_and_place() -> None:
    """Distinct multi-block pick-and-place turns and successful holding=True grasps never collapse."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "S2 planner"},
        {"role": "user", "content": "Place all 4 blocks into the basket."},
    ]
    block_coords = [(0.15, -0.10), (0.23, 0.04), (0.31, -0.05), (0.18, 0.12)]
    for i, (x, y) in enumerate(block_coords):
        messages.append(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": f"call_pick_{i}",
                        "type": "function",
                        "function": {
                            "name": "python",
                            "arguments": json.dumps(
                                {"code": f"robot.goto(({x}, {y}, 0.02))\nrobot.gripper('close')"}
                            ),
                        },
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": f"call_pick_{i}",
                "content": f"picked block_{i}, holding=True",
            }
        )
        messages.append(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": f"call_place_{i}",
                        "type": "function",
                        "function": {
                            "name": "python",
                            "arguments": json.dumps(
                                {"code": "robot.goto((0.35, 0.15, 0.10))\nrobot.gripper('open')"}
                            ),
                        },
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": f"call_place_{i}",
                "content": f"placed block_{i} in basket",
            }
        )

    compacted, stats = collapse_repeated_action_cycles(messages)
    assert stats == {"collapsed_cycle_turns": 0, "collapsed_cycle_runs": 0}
    assert len(compacted) == len(messages)

    # Also verify chat_completions wires cycle collapse & reports metadata cleanly
    eng, _proc, _vlm, _toggles = _make_stub_engine(["Re-localizing workspace with find()."])
    resp = eng.chat_completions(messages)
    assert resp["uniduplex_meta"]["collapsed_cycle_turns"] == 0
    assert resp["uniduplex_meta"]["collapsed_cycle_runs"] == 0


# ---------------------------------------------------------------------------
# P0-3e: Default s2_repetition_penalty=1.05 & Tail Nudge Placement
# ---------------------------------------------------------------------------


def test_chat_completions_default_and_explicit_repetition_penalty() -> None:
    """chat_completions applies default repetition_penalty=1.05 when omitted, respects explicit 1.0."""
    eng, _proc, vlm, _toggles = _make_stub_engine(["Action 1", "Action 2"])

    # Default (repetition_penalty=None) -> applies config.s2_repetition_penalty == 1.05
    resp_default = eng.chat_completions([{"role": "user", "content": "Sort blocks."}])
    assert vlm.generate_calls[0]["repetition_penalty"] == 1.05
    assert resp_default["uniduplex_meta"]["sampling"]["repetition_penalty"] == 1.05

    # Explicit repetition_penalty=1.0 -> respected cleanly (not overridden by 1.05)
    resp_explicit_one = eng.chat_completions(
        [{"role": "user", "content": "Sort blocks."}],
        repetition_penalty=1.0,
    )
    assert "repetition_penalty" not in vlm.generate_calls[1]
    assert "repetition_penalty" not in resp_explicit_one["uniduplex_meta"]["sampling"]


def test_look_collapse_places_nudge_at_very_tail_of_active_loop() -> None:
    """Active repeated robot.look() tail loop appends recovery nudge directly onto final tool obs."""
    b64_img = _make_b64_png((100, 120, 140))
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "S2 planner"},
        {"role": "user", "content": "Sort the colored blocks."},
    ]
    for i in range(4):
        messages.append(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": f"call_crop_look_{i}",
                        "type": "function",
                        "function": {
                            "name": "python",
                            "arguments": json.dumps({"code": "robot.look('agentview', crop=(0.2, 0.2, 0.8, 0.8))"}),
                        },
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": f"call_crop_look_{i}",
                "content": [
                    {"type": "text", "text": f"crop_obs_{i}"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                ],
            }
        )

    compacted, stats = collapse_repeated_look_turns(messages)
    assert stats == {"collapsed_turns": 3, "collapsed_runs": 1}
    # Final message is still the latest tool observation (Jinja-safe) with nudge at its very tail
    assert compacted[-1]["role"] == "tool"
    assert compacted[-1]["tool_call_id"] == "call_crop_look_3"
    tail_parts = compacted[-1]["content"]
    assert isinstance(tail_parts, list)
    assert tail_parts[0] == {"type": "text", "text": "crop_obs_3"}
    assert tail_parts[1]["type"] == "image_url"
    assert tail_parts[-1]["type"] == "text"
    assert "collapsed 3 repeated identical look() turns" in tail_parts[-1]["text"]
