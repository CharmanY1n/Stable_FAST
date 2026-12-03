# Stable-FAST

Stable-FAST adapts the length of action chunks for autoregressive vision-language-action models. A fixed number of robot steps can encode to different numbers of FAST tokens, which changes how long the policy takes to produce its next action sequence. This implementation uses a discrete cosine transform (DCT) to select chunk boundaries before fitting the tokenizer and fine-tuning π₀-FAST in JAX/Flax.

[Robot demonstrations](#comparison_demo) · [Trajectory preprocessing](preprocess/preprocess.py) · [Training configuration](src/openpi/training/config.py)

<a id="comparison_demo"></a>

## Robot demonstrations

Two AgileX Piper runs start with the orange block beside a bowl and a white basket. Follow the gripper from its starting position to the block and compare the pauses between motions. This clip shows one of the ten object tasks.

https://github.com/user-attachments/assets/d0f927c9-6d50-424a-998d-684415dd7850

**Object tasks** · [Block](https://github.com/user-attachments/assets/d0f927c9-6d50-424a-998d-684415dd7850) · [Bowl](https://github.com/user-attachments/assets/53b4be04-4297-4162-9d10-fee7a12bc6c7) · [Bread](https://github.com/user-attachments/assets/4319e883-3b18-4060-849a-09e1bdd3ed1c) · [Cube](https://github.com/user-attachments/assets/990f1c31-3e00-49c7-8031-4c3b9d86d0cd) · [Heart](https://github.com/user-attachments/assets/6246ae94-bda4-491b-a4bc-dc8abe02fb4e) · [Lemon](https://github.com/user-attachments/assets/468583da-548c-4f93-8210-3d619cb1cb49) · [Paper](https://github.com/user-attachments/assets/1b021c93-d900-4814-85ff-600231f31a3d) · [Plate](https://github.com/user-attachments/assets/5f593d5a-2c1b-49e3-8d86-0637ebff5a13) · [Tape](https://github.com/user-attachments/assets/a971f741-ae84-438a-a426-03b351019602) · [Watermelon](https://github.com/user-attachments/assets/82a81c20-a455-43ac-8f02-9fcd078dc49f)

**Additional comparisons** · [Bussing](https://github.com/user-attachments/assets/ca99ad29-98a5-4197-a034-45c92d255342) · [Sorting](https://github.com/user-attachments/assets/1c95b08e-d18d-459e-856b-c5f2c21f864b)

## How actions become training samples

1. Start with normalized actions grouped by episode. [`adaptive_chunking_rev4`](preprocess/preprocess.py) adjusts the number of consecutive steps in each chunk using a target count of non-zero, rounded DCT coefficients. It returns the chunks and their lengths for each episode.
2. Fit the [FAST tokenizer](https://huggingface.co/physical-intelligence/fast) on the processed chunks. Use `rechunk_and_save` from the same preprocessing module to write the corresponding LeRobot samples to NPZ files. The [NPZ dataset reader](src/openpi/training/my_custome_dataset.py) loads them for training.
3. In [`pi0_fast_libero_adaptive`](src/openpi/training/config.py), point `repo_id` to the processed dataset directory. Set the normalization asset and tokenizer paths for your environment. The checked-in chunking threshold is calibrated for the original action data and scale.

For a custom dataset, the preprocessing steps can be run from the repository root after loading `normalized_episodes` (arrays of time steps × action dimensions, grouped by episode).

```python
from transformers import AutoProcessor
from preprocess.preprocess import adaptive_chunking_rev4, rechunk_and_save

chunks, lengths = adaptive_chunking_rev4(normalized_episodes, scale=10)
tokenizer = AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True)
tokenizer.fit(chunks).save_pretrained("adaptive_tokenizer")
rechunk_and_save(parquet_dir, output_dir, lengths)
```

Set `parquet_dir` to the episode Parquet directory and `output_dir` to your target dataset directory. Use the same episode order for the normalized actions and the sorted Parquet files.

## Training on LIBERO

This project builds on [openpi](https://github.com/Physical-Intelligence/openpi). Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and clone the repository with its submodules.

```bash
git clone --recurse-submodules https://github.com/CharmanY1n/Stable_FAST.git
cd Stable_FAST
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

For raw LIBERO trajectories, start with the [dataset conversion example](examples/libero/convert_libero_data_to_lerobot.py). After preparing the NPZ data, tokenizer and local paths above, compute normalization statistics and start fine-tuning.

```bash
uv run scripts/compute_norm_stats.py --config-name pi0_fast_libero_adaptive
uv run scripts/train.py pi0_fast_libero_adaptive --exp-name=my_experiment
```

## Serving a checkpoint

Replace `SAVED_STEP` with a checkpoint step number saved by your run.

```bash
uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi0_fast_libero_adaptive \
  --policy.dir=checkpoints/pi0_fast_libero_adaptive/my_experiment/SAVED_STEP
```

[LIBERO evaluation](examples/libero/README.md) · [Remote inference](docs/remote_inference.md) · [Normalization assets](docs/norm_stats.md)
