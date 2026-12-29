# Stem Fission for UVR 6

Runs Meta's [Stem Fission](https://github.com/facebookresearch/stem-fission) inside [Ultimate Vocal Remover 6](https://github.com/Anjok07/ultimatevocalremovergui). Both the Large and Small models are supported.

This is an unofficial add-on. It isn't made or supported by Meta or the UVR team.

## Requirements

- UVR 6 on Windows (tested with 6.0.3, NVIDIA build)
- An NVIDIA GPU. Large uses about 7 GB of VRAM, so it needs an 8 GB card with other GPU-heavy apps closed. Small uses about 4 GB
- [uv](https://docs.astral.sh/uv/getting-started/installation/), only for the installer
- About 11 GB of free disk space while installing `all`

macOS, Linux, AMD and DirectML builds are untested.

## Install

Close UVR, download this repository, open a terminal in its folder and run:

```
uv run install.py "C:\path\to\UVR6"
```

This installs Large for vocals and instrumental. Add another option to the end for the other models:

| Option | Model | Stems | Size in UVR |
|---|---|---|---|
| `vocals` (default) | Large | Vocals, Instrumental | 1.8 GB |
| `4stem` | Large | Vocals, Drums, Bass, Other | 2.1 GB |
| `small` | Small | Vocals, Drums, Bass, Other | 0.9 GB |
| `all` | All three | | 4.8 GB |

The weights come from Meta's [Hugging Face page](https://huggingface.co/facebook/stem-fission) and are checked against their SHA-256. You can delete the `downloads` folder afterwards.

Start UVR, choose **MDX-Net** and pick a model starting with `stem_fission`.

If a UVR update removes the add-on, put the code back with `uv run install.py "C:\path\to\UVR6" code`.

## Quality and speed

Large has the best quality. Small is much faster. Raise UVR's **Overlap** setting for more quality:

| Overlap | Large, same as Meta's | Small, same as Meta's | Time |
|---|---|---|---|
| 2 | `high` | `medium` or `high` | 1x |
| 4 | `highest` | `highest` | about 2x |

Large always runs all 3 refinement passes, the most Meta's tool uses. Small has no refinement passes.

Leave **Segment Size** on Default. The models work on 8-second chunks.

On an RTX 2080 at overlap 2, a 4-minute song takes an estimated 5 minutes with Large `vocals`, 14 minutes with Large `4stem` and under 1 minute with Small.

## How it works

UVR 6 loads model types from `uvr6/archs/variants`. The installer adds one file there and Meta's network in `uvr6/archs/stem_fission`. It changes none of UVR's own files. It also merges Meta's separate encoder and separator weights into the single file UVR expects.

On NVIDIA GPUs the models run in fp16 instead of Meta's bf16, which GPUs before the RTX 30 series only emulate. On an RTX 2080, bf16 was over 20 times slower with Small.

On short clips, UVR's output matched Meta's own code run in fp16: 54 dB SNR for Large `vocals`, and 41 to 73 dB for Small's stems. Large `4stem` ran correctly but wasn't compared.

## Uninstall

Delete these from your UVR folder:

- `uvr6\archs\stem_fission`
- `uvr6\archs\variants\stem_fission.py`
- `models\MDX_Net_Models\stem_fission_v1_*.ckpt`

## License

MIT, see [LICENSE](LICENSE). `encoder.py`, `separator.py` and `rotary.py` are Meta's, with only their imports changed, under Meta's [MIT license](uvr6/archs/stem_fission/LICENSE). The encoder weights derive from [PupuM2D](https://github.com/sizigi/PupuM2D), also [MIT](uvr6/archs/stem_fission/LICENSE_PupuM2D).
