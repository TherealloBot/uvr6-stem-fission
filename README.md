# Stem Fission for UVR 6

Run Meta's [Stem Fission](https://github.com/facebookresearch/stem-fission) inside [Ultimate Vocal Remover 6](https://github.com/Anjok07/ultimatevocalremovergui).

This is an unofficial add-on. It isn't made or supported by Meta or the UVR team.

## Run it in Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TherealloBot/uvr6-stem-fission/blob/main/stem_fission_colab.ipynb)

No UVR or GPU needed. Run the cell, open the `gradio.live` link and drop your songs in.

## Install

You need UVR 6 on Windows with an NVIDIA GPU, and [uv](https://docs.astral.sh/uv/getting-started/installation/) to run the installer. Other setups are untested.

1. Close UVR.
2. Download this repository and open a terminal in its folder.
3. Run:

```
uv run install.py "C:\path\to\UVR6"
```

4. Open UVR, choose **MDX-Net** and pick the model starting with `stem_fission`.

This installs the vocals and instrumental model. For vocals, drums, bass and other, add `4stem` to the end of the command. For both, add `all`.

The weights are downloaded from Meta's [Hugging Face page](https://huggingface.co/facebook/stem-fission). You can delete the `downloads` folder afterwards.

If a UVR update removes the add-on, run the same command with `code` on the end.

## Settings

- **Overlap:** 2 is the same as Meta's `high` quality. 4 is the same as `highest` and takes about twice as long.
- **Segment Size:** leave it on Default.

## Uninstall

Delete these from your UVR folder:

- `uvr6\archs\stem_fission`
- `uvr6\archs\variants\stem_fission.py`
- `models\MDX_Net_Models\stem_fission_*.ckpt`

## License

MIT, see [LICENSE](LICENSE). `encoder.py`, `separator.py` and `rotary.py` are Meta's, with only their imports changed, under Meta's [MIT license](uvr6/archs/stem_fission/LICENSE). The encoder weights derive from [PupuM2D](https://github.com/sizigi/PupuM2D), also [MIT](uvr6/archs/stem_fission/LICENSE_PupuM2D).
