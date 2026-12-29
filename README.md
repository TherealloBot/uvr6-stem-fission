# Stem Fission for UVR 6

Runs Meta's [Stem Fission](https://github.com/facebookresearch/stem-fission) `v1-Large` inside [Ultimate Vocal Remover 6](https://github.com/Anjok07/ultimatevocalremovergui).

This is an unofficial add-on. It isn't made or supported by Meta or the UVR team.

## Requirements

- UVR 6 on Windows (tested with 6.0.3, NVIDIA build)
- An NVIDIA GPU with 8 GB of VRAM. It uses about 7 GB, so close other GPU-heavy apps
- [uv](https://docs.astral.sh/uv/getting-started/installation/), only for the installer
- About 8 GB of free disk space while installing `all`

macOS, Linux, AMD and DirectML builds are untested.

## Install

Close UVR, download this repository, open a terminal in its folder and run:

```
uv run install.py "C:\path\to\UVR6"
```

This installs the vocals/instrumental model. Add `4stem` or `all` to the end for the others:

| Option | Stems | Size in UVR |
|---|---|---|
| `vocals` (default) | Vocals, Instrumental | 1.8 GB |
| `4stem` | Vocals, Drums, Bass, Other | 2.1 GB, about 3x slower |
| `all` | Both models | 3.9 GB |

The weights come from Meta's [Hugging Face page](https://huggingface.co/facebook/stem-fission) and are checked against their SHA-256. You can delete the `downloads` folder afterwards.

Start UVR, choose **MDX-Net** and pick `stem_fission_v1_large_vocals.ckpt` or `stem_fission_v1_large_4stem.ckpt`.

If a UVR update removes the add-on, put the code back with `uv run install.py "C:\path\to\UVR6" code`.

## Quality and speed

Both models always run all 3 refinement passes, the most Meta's tool uses. UVR's **Overlap** setting does the rest:

| Overlap | Same as Meta's | Time |
|---|---|---|
| 2 | `high` | 1x |
| 4 | `highest` | about 2x |

Leave **Segment Size** on Default. The model works on 8-second chunks.

On an RTX 2080 at overlap 2, the vocals model takes roughly 5 seconds for every 4 seconds of music.

## How it works

UVR 6 loads model types from `uvr6/archs/variants`. The installer adds one file there and Meta's network in `uvr6/archs/stem_fission`. It changes none of UVR's own files. It also merges Meta's separate encoder and separator weights into the single file UVR expects.

On NVIDIA GPUs the model runs in fp16 instead of Meta's bf16, which GPUs before the RTX 30 series only emulate. On an RTX 2080, bf16 was over 20 times slower with the small model.

On an 8-second clip, the vocals from UVR matched Meta's own code run in fp16 at 54 dB SNR.

## Uninstall

Delete these from your UVR folder:

- `uvr6\archs\stem_fission`
- `uvr6\archs\variants\stem_fission.py`
- `models\MDX_Net_Models\stem_fission_v1_large_*.ckpt`

## License

MIT, see [LICENSE](LICENSE). `encoder.py`, `separator.py` and `rotary.py` are Meta's, with only their imports changed, under Meta's [MIT license](uvr6/archs/stem_fission/LICENSE). The encoder weights derive from [PupuM2D](https://github.com/sizigi/PupuM2D), also [MIT](uvr6/archs/stem_fission/LICENSE_PupuM2D).
