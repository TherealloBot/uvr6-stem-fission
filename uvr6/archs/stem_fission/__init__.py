"""Stem Fission (Meta, MIT license) for UVR6: the published networks behind UVR's one-model interface.

encoder.py, separator.py and rotary.py are Meta's files (github.com/facebookresearch/stem-fission,
commit 68b464e) with only their imports changed. This file joins an encoder and its separators into
one network that takes a chunk of the song and returns the stems.

Precision: fp16 on CUDA, fp32 elsewhere. Meta's tool uses bf16, which GPUs before the RTX 30 series
only emulate (about 25 times slower on an RTX 2080, with the same result).

Memory: the separator's big layers treat every band or frame on its own, so they run in slices
(``run_in_slices``). The arithmetic is the same and the peak is much lower.
"""
import torch
import torch.nn.functional as F
from torch import nn

from .encoder import AudioEncoder, EncoderConfig
from .separator import Separator, SeparatorConfig, SpectralAttention, TransformerBlock

CHUNK_LENGTH = 8 * 44100
SLICE_TOKENS = 32768         # tokens a separator layer works on at a time

_LARGE = dict(stems=1, dim=512, heads=8, bands=256, spectral_dim=192, spectral_heads=8, feature_layers=33)

# per published model: encoder, separator, and what each separator returns, in order
SPECS = {
    "v1-Small": (
        EncoderConfig(dim=1024, depth=24),
        SeparatorConfig(stems=4, dim=384, heads=6, bands=128, spectral_dim=128, spectral_heads=4, feature_layers=25,
                        strides=(1, 2, 4, 8, 8, 4, 2, 1), conv_kernel=9, value_gain=True),
        (("drums", "bass", "other", "vocals"),),
    ),
    "v1-Large": (
        EncoderConfig(dim=1280, depth=32),
        SeparatorConfig(**_LARGE, refinement_passes=3),
        (("vocals",), ("drums",), ("bass",)),
    ),
}


def _sliced(forward, dim: int):
    """``forward`` over slices of its input along ``dim``, whose entries do not depend on each other."""
    def run(x, *args):
        size = max(1, SLICE_TOKENS // x.shape[dim + 1])
        if x.shape[dim] <= size:
            return forward(x, *args)
        return torch.cat([forward(part, *args) for part in x.split(size, dim)], dim)
    return run


def run_in_slices(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, TransformerBlock):        # [bands or frames, sequence, dim]
            module.forward = _sliced(module.forward, 0)
        elif isinstance(module, SpectralAttention):     # [batch, frames, keys, dim]
            module.forward = _sliced(module.forward, 1)


class StemFission(nn.Module):
    """[batch, 2, samples] -> [batch, len(outputs), 2, samples].

    ``separators`` picks which of the model's separators are in the file (all by default). An output
    no separator makes is the mixture minus everything that was separated.
    """

    def __init__(self, model: str, outputs, separators=None, passes: int = 1) -> None:
        super().__init__()
        if model not in SPECS:
            raise ValueError(f"unknown Stem Fission model {model!r}")
        encoder, separator, groups = SPECS[model]
        if separators is not None:
            groups = tuple(g for g in groups if g[0] in separators)
        self.made = [name for group in groups for name in group]
        self.wanted = [str(o).lower() for o in outputs]
        if sum(name not in self.made for name in self.wanted) > 1:
            raise ValueError(f"{model} makes {self.made}, the config asks for {self.wanted}")
        self.passes = int(passes)
        with torch.device("meta"):          # the weights replace these tensors, see load_state_dict
            self.encoder = AudioEncoder(encoder)
            self.separators = nn.ModuleList(Separator(separator) for _ in groups)
        run_in_slices(self.separators)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = True):
        return super().load_state_dict(state_dict, strict=strict, assign=True)

    def forward(self, mixture):
        parameter = next(self.parameters())
        dtype = torch.float16 if parameter.device.type == "cuda" else torch.float32
        if parameter.dtype != dtype:
            self.to(dtype)
        samples = mixture.shape[-1]
        mixture = mixture.float()
        padded = F.pad(mixture, (0, max(0, CHUNK_LENGTH - samples)))
        features = self.encoder(mixture)
        made = torch.cat([s(padded, features, self.passes) for s in self.separators], dim=1)[..., :samples]
        stems = {name: made[:, i] for i, name in enumerate(self.made)}
        rest = mixture - made.sum(1)
        return torch.stack([stems.get(name, rest) for name in self.wanted], dim=1)
