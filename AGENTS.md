# AGENTS.md

chibi-asr-v2 is a small streaming Japanese speech recognizer: 16 kHz audio to its display text, written while the
speaker talks, 320 ms at a time, with fillers that can be left out and words a user registers. It succeeds
simulacra-inc/chibi-asr with another network and another output (no reading in kana), so it has a repository of its
own. This repository holds the Python package that is the reference for what the model computes, the conversion of
the trained checkpoint into the released folder, and the evaluation. The training ran once in a private lab, with
data added during it, and the card describes it instead of shipping it as code. chibi-runtime converts the
checkpoint to GGUF and runs it in the browser; nothing of GGUF, wasm or the browser belongs here.

## Layout

- `src/chibi_asr_v2/`: the package, for inference only and without k2 or icefall. `config.py` holds the checkpoint's
  settings and reads and writes a checkpoint folder. `audio.py` is the log-mel, `zipformer.py` the encoder, whose one
  code path reads a chunk after the state of the last or a whole utterance as one chunk, and `model.py` the
  convolutions before it, the stateless predictor and the joiner. `search.py` holds greedy and modified beam search
  and `words.py` the user dictionary. `infer.py` is `load(folder)`, recognition of a whole utterance or a stream, and
  the computation from samples to text stage by stage, which chibi-runtime and speech.cpp dump as their reference.
  `convert.py` makes the released folder from the lab's checkpoint and holds the released constants, and `cli.py` is
  the one command `chibi-asr-v2` (recognize, convert). The evaluation is still to be written.
- `tools/check_against_lab.py`: compares the package on a released folder with the lab's code on the checkpoint it came
  from, stage by stage and by the tokens written; it needs the lab's checkout. Run it after a change to the
  computation or a conversion.
- `benchmarks/haas-ja-v1.5-card.csv`: other models' results on asr-ja-bench v2.0, transcribed from the image of
  Haas-ja-v1.5's card (third-intelligence/Haas-ja-v1.5 at 47249ad0, `assets/cer_table.png`), which publishes them
  only as an image. Each row's weighted mean was recomputed from its sets and their hours to check the reading.
- `benchmarks/haas-ja-v1.5-streaming.csv`: the streaming results the same card gives only in a figure of CER strict
  against latency (`assets/streaming.png`), the points it labels; the tables show its default, 0.80 s.
- `benchmarks/haas-ja-v1.5-models.csv`: the repository and parameter count of each open model in that table, and
  where the count comes from.
- `benchmarks/measured.csv`: the models that table leaves out, measured by us on asr-ja-bench v2.0 with jacer 1.2.0,
  with each model's repository, revision, parameters, mode and decoding.
- `benchmarks/chibi-asr-v2.csv`: this model's one scoring, each decoding streaming and with full context.
- `benchmarks/table.py`: writes `docs/benchmarks.md`, its text, the tables and their notes, from these CSVs; on the
  whole utterance the tables list only the open models under 10% and those up to 300M parameters under 12%, one of
  each family (`SAME_FAMILY`), and `--all` prints every model instead.
  `benchmarks/scatter.py` draws the figure of accuracy against size from the same rows into `assets/`, with
  headless Chrome through `benchmarks/figure.py`. It shows the open models of the whole-utterance table, the streaming
  models under `CUT` but `SAME_FAMILY`, and each company's best API.
- `benchmarks/noise.csv`: CER strict of each of asr-ja-noise-bench v1.0's 31 conditions for this model and the
  models compared with it, measured by us with jacer 1.2.0, with each model's repository, revision and decoding;
  `benchmarks/haas-ja-v1.5-noise.csv`, the three figures Haas-ja-v1.5's card gives; `benchmarks/noise.py` draws the
  noise figure from them, and `benchmarks/table.py` puts its table into `docs/benchmarks.md`.
- `tests/`: one `test_<module>.py` per module tested. Data, runs, checkpoints and audio stay out of Git.
- `docs/benchmarks.md`: the benchmarks' text, tables and notes, written by `benchmarks/table.py`; change the script or
  the CSVs and run it again rather than editing the file. The README keeps the figures and a summary.
- `huggingface/README.md`: the card of the Hugging Face repository.
- `assets/`: the README's images. The banner, the icon for the repository's social image, the badges and the
  architecture diagram were made once by hand; the benchmark figures come from `benchmarks/`.

## Checkpoints

- A checkpoint is a folder: `model.safetensors`, float32 under the names the model gives, and `config.json` with
  `format`, `model`, `name`, `version`, `license`, `source` (this repository and the commit), `data` (the credits of
  the training data and of the teacher whose transcripts were the labels) and every constant the computation uses.
  Nothing is filled in from a default.
- The names are those of the trained icefall model, plus `frontend.mean` and `frontend.std` for the log-mel's
  normalisation. The predictor's embedding and the joiner's output layer are two matrices; the released model was
  trained without tying them. `convert.py` leaves out what inference never uses: the CTC head (`ctc_output`), the
  simple joiner of the pruned RNN-T loss (`simple_am_proj`, `simple_lm_proj`) and each layer's own `bypass_scale`.
- A change of a parameter's name or shape, or of a key's meaning, raises `format`.

## Code

- Comments are English, few, and say only what the code cannot: a quirk and the failure it causes, a measured value
  with its condition and date, a constraint, or why the simpler way was rejected.
- A file approaching 500 lines calls for a review of its responsibilities; split it along a coherent part.
- No fallback: fail loudly rather than degrade silently.
- A failing test points to a defect; no test fails on a deliberate change of wording, a name or a configured value.

## Benchmarks

- asr-ja-bench is scored once for a released model and its decodings, after the development sets have fixed them,
  and reported with the version it was measured on.
- Other models' figures come from Haas-ja-v1.5's card where its table has them. The models it leaves out were run in
  the private lab, each decoded as its own card shows at a pinned revision, and only their aggregates were kept;
  Parakeet TDT-CTC 0.6B ja, run the same way, came within 0.08 points of Haas's table on every set.

## Publishing

- The Hugging Face repository simulacra-inc/chibi-asr-v2 holds the released checkpoint at its top with
  `huggingface/README.md` as its card; both repositories stay private until the release. chibi-runtime adds its GGUF
  files under `chibi-runtime/`; speech.cpp's files go to simulacra-inc/chibi-asr-v2-GGUF.
- A release is the version of `pyproject.toml`, tagged `v<version>` here and on Hugging Face when its files are
  uploaded.

## Workflow

- `uv run pytest` before committing. Commit to main as the work goes, with one English sentence in the imperative and a
  body that says what and why.
- This file, a short README.md and the generated `docs/benchmarks.md` are the documentation; nothing else goes in docs/.
