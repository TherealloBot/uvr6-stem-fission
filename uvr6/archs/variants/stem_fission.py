"""Stem Fission (Meta) as a drop-in variant. Unofficial add-on, not part of UVR6.

The network is uvr6.archs.stem_fission.
"""
from __future__ import annotations

from uvr6.inference import variants as V

KIND = "StemFission"
MARKERS = ("encoder.patch_embedding.weight", "encoder.blocks.0.qkv.weight",
           "separators.0.adapters.0.layer_weight", "separators.0.encoder.attention.queries")


def claims_state_dict(keys) -> bool:
    keys = frozenset(keys)
    return all(marker in keys for marker in MARKERS)


def detect(signals: V.Signals) -> bool:
    if signals.state_keys:
        return claims_state_dict(signals.state_keys)
    return signals.model_type == KIND


def build(config, device):
    from uvr6.archs.stem_fission import StemFission

    model = V.config_section(config, "model")
    training = V.config_section(config, "training")
    target = V.section_value(training, "target_instrument", None)
    outputs = [target] if target else list(V.section_value(training, "instruments", ()))
    return StemFission(V.section_value(model, "name"), outputs, V.section_value(model, "separators", None),
                       V.section_value(model, "passes", 1))


V.register(V.ModelVariant(
    name="stem_fission", family="Stem Fission", label="Stem Fission: Meta's separator on pre-learned embeddings",
    model_type=None, kind=KIND, detect=detect, build=build, priority=20, claims_state_dict=claims_state_dict,
))
