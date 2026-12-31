<p align="center"><img src="assets/banner.png" alt="chibi-asr-v2" width="768"></p>

<p align="center">A small streaming Japanese speech recognizer: 16 kHz audio to its display text, 320 ms at a time.</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> · <a href="#install">Install</a> · <a href="#quick-start">Quick start</a> · <a href="#training">Training</a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="assets/badges/license.svg"></a>
  <img alt="Parameters: 25.0M" src="assets/badges/parameters.svg">
  <img alt="Streaming: 320 ms chunks" src="assets/badges/streaming.svg">
  <img alt="Weights: 100 MB float32" src="assets/badges/weights.svg">
  <img alt="Python 3.11" src="assets/badges/python.svg">
</p>

chibi-asr-v2 writes what a speaker says while they are talking, 320 ms at a time, and the same weights also read a
whole utterance at once. Fillers such as えー and あの can be written or left out, words a user registers are
preferred, and noise, music and reverberation were mixed into its training audio. It succeeds
[chibi-asr](https://github.com/simulacra-inc/chibi-asr) with a Zipformer transducer and writes the display text only.

The weights are on Hugging Face at [simulacra-inc/chibi-asr-v2](https://huggingface.co/simulacra-inc/chibi-asr-v2).

## Benchmarks

Accuracy is the character error rate on [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench)
v2.0 (19,817 utterances from eight sets, 25.6 hours), scored with [jacer](https://github.com/third-intelligence/jacer)
1.2 as [Haas-ja-v1.5's card](https://huggingface.co/third-intelligence/Haas-ja-v1.5) scores it: CER strict weighted
by hours, flex in parentheses, which accepts a word in kanji or in kana, and kana, which compares the readings.
chibi-asr-v2's figures are the released package's, with beam search of 8 and fillers written, after the development
sets had fixed every setting; greedy search gives 8.99% streaming and 7.17% on the whole utterance. The other models'
figures are from Haas-ja-v1.5's card where it has them, and those marked † were run here as their cards show.
The whole-utterance table lists the open models under 10% and those up to 300M parameters under 12%, one model of
each family. [benchmarks/](benchmarks/) has each model's revision and decoding, and `python benchmarks/table.py --all`
prints every model, the cloud APIs included.

<img src="assets/benchmarks-size.png" alt="CER strict on asr-ja-bench v2.0 against the number of parameters, for the open models under 10%, those up to 300M parameters under 12%, and the cloud APIs" width="920">

### Streaming

| Model | Parameters | CER, strict (flex) | CER, kana |
|---|---:|---:|---:|
| [Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5)<sup>1</sup> | 629.0M | 5.55 | – |
| **chibi-asr-v2** | 25.0M | **8.60 (6.36)** | **4.16** |
| [moonshine-streaming-small-ja](https://huggingface.co/moonshine-ai/moonshine-streaming-small-ja)† | 112.9M | 9.18 (6.98) | 4.86 |
| [nemotron-3.5-asr-streaming-japanese](https://huggingface.co/Parakeet-Inc/nemotron-3.5-asr-streaming-japanese)†<sup>2</sup> | 626.6M | 9.89 (7.42) | 4.44 |
| [moonshine-streaming-tiny-ja](https://huggingface.co/moonshine-ai/moonshine-streaming-tiny-ja)† | 27.0M | 10.87 (8.66) | 5.80 |
| [TinyASR ja](https://huggingface.co/TelegramMessenger/TinyASR)†<sup>3</sup> | 66.5M | 10.98 (8.69) | 6.28 |
| [nemotron-3.5-asr-streaming-0.6b-ja-dialogue](https://huggingface.co/dena-ai/nemotron-3.5-asr-streaming-0.6b-ja-dialogue)† | 638.0M | 11.90 (9.29) | 5.97 |
| [nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)† | 638.0M | 12.05 (9.83) | 6.65 |
| [sherpa-onnx-streaming-zipformer-ar_en_id_ja_ru_th_vi_zh-2025-02-10](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-ar_en_id_ja_ru_th_vi_zh-2025-02-10)† | 304.4M | 15.99 (11.30) | 8.62 |
| [chibi-asr 0.1.0](https://huggingface.co/simulacra-inc/chibi-asr)†<sup>4</sup> | 27.7M | 25.53 (23.82) | 21.49 |

### Whole utterance

| Model | Parameters | CER, strict (flex) | CER, kana |
|---|---:|---:|---:|
| [Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5) | 629.0M | 5.11 (2.97) | 2.13 |
| [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | 2,147.3M | 5.84 (3.53) | 2.46 |
| [KLab-ASR v1.0](https://huggingface.co/TUT-SLP-lab/KLab-ASR-v1.0) | 612.9M | 5.98 (3.65) | 2.73 |
| [Kanaria v1.0](https://huggingface.co/Parakeet-Inc/kanaria)<sup>5</sup> | 263.3M | 6.35 (3.99) | 2.70 |
| [Nemotron 3.5 Transcribe 30B-A4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) | 33,697.1M | 6.59 (4.35) | 3.49 |
| **chibi-asr-v2** | 25.0M | **6.95 (4.73)** | **3.02** |
| [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3) | 1,543.5M | 7.12 (4.89) | 3.35 |
| [Parakeet TDT+CTC 0.6B (ja)](https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja) | 622.5M | 7.15 (3.76) | 2.79 |
| [Granite-Speech 5.0 470m TurboCTC](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc) | 473.0M | 7.15 (4.62) | 3.64 |
| [reazonspeech-k2-v2](https://huggingface.co/reazon-research/reazonspeech-k2-v2)† | 159.3M | 7.28 (4.20) | 3.09 |
| [Qwen3-ASR 1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | 2,349.2M | 7.53 (5.21) | 3.55 |
| [Kotoba-Whisper v2.0](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0) | 756.4M | 7.93 (5.64) | 3.74 |
| [FunASR Nano (2512)](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512) | 868.9M | 9.23 (7.07) | 4.93 |
| [japanese-zipformer-base-k2-rs35kh](https://huggingface.co/reazon-research/japanese-zipformer-base-k2-rs35kh)† | 96.5M | 10.37 (7.86) | 7.70 |
| [whisper-ja-51M](https://huggingface.co/efwkjn/whisper-ja-51M)† | 51.4M | 10.90 (8.53) | 5.70 |
| [TinyASR ja](https://huggingface.co/TelegramMessenger/TinyASR)† | 66.5M | 11.07 (8.80) | 6.47 |
| [chibi-asr 0.1.0](https://huggingface.co/simulacra-inc/chibi-asr)† | 27.7M | 11.94 (9.35) | 6.41 |

† Measured here; the other models' figures are from Haas-ja-v1.5's card.

1. From the figure of streaming results on Haas-ja-v1.5's card, at its default algorithmic latency of 0.80 s (a 160 ms chunk and 640 ms of right context); it gives 5.91% at 0.56 s, the shortest it shows, and no flex or kana. By the same measure chibi-asr-v2's latency is about 0.45 s: a 320 ms chunk and the 130 ms its convolutions read to the right of it.
2. Measured with a Python port of Parapper-ASR's offline path (v0.6.0), not with Parapper-ASR itself.
3. The final text of the library's live session, which reads the open sentence again with full context as it goes.
4. The text chibi-asr 0.1.0 writes while the speaker talks, before it reads the whole utterance again.
5. Kanaria's figures are Haas-ja-v1.5's. Its authors' engine, Parapper-ASR, adds 320 ms of silence on each side of an utterance, and the example on its model card now does the same; with that example we measured 6.15% (flex 3.83%, kana 2.57%).

### Noise

[asr-ja-noise-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-noise-bench) v1.0 reads 2,500 clips of
JSUT, JVNV and JVS clean and mixed with five noises (cafe, domestic, music, urban and white) at six signal-to-noise
ratios, 31 conditions in all, scored as above. Each ratio below is the mean over the five noises, and the last column
is the mean over the 30 noisy conditions. The other models are those near chibi-asr-v2's accuracy, run here as for
asr-ja-bench, with Kanaria's v1.0 example; Haas-ja-v1.5's figures are from its card, which gives clean, 0 dB and the
mean only. [benchmarks/noise.csv](benchmarks/noise.csv) has every condition.

<img src="assets/benchmarks-noise.png" alt="CER strict on asr-ja-noise-bench v1.0 against the signal-to-noise ratio, streaming and on the whole utterance" width="920">

| Model | Parameters | Clean | 0 dB | 5 dB | 10 dB | Mean with noise |
|---|---:|---:|---:|---:|---:|---:|
| *Streaming* | | | | | | |
| **chibi-asr-v2** | 25.0M | 7.37 | 14.11 | 9.36 | 8.00 | 8.92 |
| nemotron-3.5-asr-streaming-japanese | 626.6M | 9.00 | 18.84 | 12.63 | 10.52 | 11.69 |
| TinyASR ja | 66.5M | 9.41 | 19.65 | 12.50 | 10.43 | 11.87 |
| moonshine-streaming-small-ja | 112.9M | 8.32 | 25.19 | 13.65 | 10.23 | 12.88 |
| moonshine-streaming-tiny-ja | 27.0M | 9.98 | 33.48 | 17.95 | 12.68 | 15.82 |
| *Whole utterance* | | | | | | |
| Haas-ja-v1.5 | 629.0M | 4.52 | 6.35 | – | – | 5.07 |
| Kanaria v1.0 | 263.3M | 5.51 | 9.42 | 6.94 | 6.22 | 6.68 |
| reazonspeech-k2-v2 | 159.3M | 7.07 | 9.57 | 7.51 | 6.89 | 7.33 |
| **chibi-asr-v2** | 25.0M | 6.49 | 10.53 | 7.82 | 7.00 | 7.52 |
| Parakeet TDT+CTC 0.6B (ja) | 622.5M | 7.49 | 9.25 | 7.78 | 7.40 | 7.72 |
| Whisper large-v3 | 1,543.5M | 5.96 | 14.09 | 9.26 | 8.01 | 8.70 |

## Fillers and registered words

Six fillers have tokens of their own: えー、, あの、, あのー、, えっと、, えーと、 and ええと、. Left out, these tokens are
dropped, and so is one of them spelled in ordinary characters where a token could stand: at the start of the text,
after a dropped filler, or after 、, 。, ？ or ！.

A registered word gets a bonus for each of its characters while a hypothesis of beam search spells it, as icefall's
ContextGraph gives one. With the proper nouns of the development sets registered, the share of them written,
streaming with beam search of 8, rose from 70.0% to 84.8% on Common Voice 17 and from 72.2% to 91.0% on Lux. A word
that is registered but not said is sometimes written where something sounds like it: with only the other set's words
registered, CER rose by 0.08 to 0.15 points.

## Architecture

<p align="center"><img src="assets/architecture.png" alt="The network of chibi-asr-v2" width="900"></p>

The audio becomes an 80-bin log-mel spectrogram every 10 ms, and three convolutions and a ConvNeXt block shorten it to
a frame every 20 ms. A causal Zipformer encoder reads it in six stacks of two layers, each stack at its own frame rate,
from a frame every 20 ms to one every 160 ms, and gives a frame every 40 ms. The transducer's joiner combines each frame
with a stateless predictor, which looks at the last two tokens written, into scores for 4,935 tokens: 4,927 characters,
a blank, an unknown token and the six fillers. The search writes tokens from those scores, with greedy search or beam
search; it also adds the bonus of registered words, and it leaves the filler tokens out when asked.

Streaming, the encoder reads 320 ms chunks, and its attention sees the chunk and the 2.56 s before it; the first text
comes after 465 ms of audio. On a whole utterance it reads everything at once, followed by 80 ms of padding that
attention leaves out, as the shorter utterances of a training batch end; this lowered the development sets' CER by 0.2
to 0.5 points. One model was trained for both, with chunks of 320 ms, 640 ms, 1.28 s and the whole utterance.

## Requirements

- Python 3.11 or later and [uv](https://docs.astral.sh/uv/). Recognition needs PyTorch, NumPy and safetensors, and a
  CPU is enough.

## Install

```sh
git clone https://github.com/simulacra-inc/chibi-asr-v2.git
cd chibi-asr-v2
uv sync
```

## Quick start

A checkpoint is a folder with `model.safetensors` and `config.json`. The released one is downloaded with the
[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli):

```sh
hf download simulacra-inc/chibi-asr-v2 model.safetensors config.json --local-dir runs/base
```

```python
import chibi_asr_v2

rec = chibi_asr_v2.load("runs/base")
print(rec.recognize(samples).text)                  # a whole utterance: 16 kHz float samples in -1..1
print(rec.recognize(samples, fillers=False).text)   # without the filler tokens

s = rec.stream(words=["聖徳太子"])                   # registered words are preferred
for block in blocks:                                # any number of samples at a time
    for text in s.accept(block):                    # the text so far, after each 320 ms chunk
        print(text)
print(s.finish())                                   # the text of all the audio
```

Both take `beam` (1 is greedy search; 8 by default), `blank_penalty`, `words`, `word_score` and `fillers`, and
`config.json` gives each one left out. Beam search may still change its last words with later chunks; greedy search only
adds to the text, except that with fillers left out a spelled filler goes once its 、 comes, and its joiner costs an
eighth of beam search's. `recognize` and a stream should be given speech, such as the stretches a voice activity
detector finds. On audio with none, `recognize`'s beam search often writes a short interjection such as あっ！ or はい。, on
digital silence as on faint noise, and a stream sometimes does on faint noise; `recognize`'s greedy search wrote nothing
on such audio.

## Command line

```sh
uv run chibi-asr-v2 recognize runs/base a.wav                          # the whole utterance
uv run chibi-asr-v2 recognize runs/base a.wav --stream --partial       # 320 ms at a time, printing each change
uv run chibi-asr-v2 recognize runs/base a.wav --words words.txt --no-fillers
```

The audio is 16 kHz mono WAV of 16 bits. `--beam`, `--blank-penalty` and `--word-score` set the search, and
`--words` reads a file of words to prefer, one a line. `chibi-asr-v2 convert` made the released folder from the
training checkpoint.

## Training

The training ran once, in a private lab, with data added while it ran, so it is described here rather than shipped
as code. The audio is [ReazonSpeech v2](https://huggingface.co/datasets/reazon-research/reazonspeech) and, from the
third epoch, the Japanese part of [YODAS 3.1](https://huggingface.co/datasets/espnet/yodas3.1). The labels are
[Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5)'s verbatim transcripts of it, and a filler
became a filler token where Haas's style without fillers equals the verbatim text with it taken out. The augmentation
runs on the GPU: speed and volume, noise and music from MUSAN, rooms, other speech, a limited band and SpecAugment. It
began at none and reached its full strength over the following steps, since with all of it from the first step the
transducer wrote only blanks. The loss is k2's pruned RNN-T loss with an auxiliary CTC loss, and each batch takes one
of the four chunk sizes.

It trained for six epochs on six AWS g6e.xlarge instances, an NVIDIA L40S each, and ended on December 31, 2026, at step
131,723, having seen about 220,000 hours of audio. The released weights are the average from the end of the fifth
epoch to the end of the sixth. Every setting after that was chosen on two development sets, 1,024 utterances of
Common Voice 17's development set and 424 of the Lux Japanese Speech Corpus, before asr-ja-bench was scored.

## Acknowledgements

- The training audio is [ReazonSpeech v2](https://huggingface.co/datasets/reazon-research/reazonspeech), used under
  Article 30-4 of the Japanese Copyright Act and not redistributed, and the Japanese part of
  [YODAS 3.1](https://huggingface.co/datasets/espnet/yodas3.1) (CC BY 4.0).
- The labels are the transcripts of [Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5)
  (Apache-2.0).
- The augmentation mixes in the noise and music of [MUSAN](https://www.openslr.org/17/) (CC BY 4.0) and the simulated
  room impulse responses of [OpenSLR 28](https://www.openslr.org/28/) (Apache-2.0).
- The development sets are [Common Voice 17](https://commonvoice.mozilla.org/) (CC0) and the
  [Lux Japanese Speech Corpus](https://huggingface.co/datasets/Lami/Lux-Japanese-Speech-Corpus) (CC BY 4.0), with the
  noise of [DEMAND](https://zenodo.org/records/1227121) (CC BY 4.0) and the measured room impulse responses of
  OpenSLR 28.
- The network, the loss and the registered words follow [icefall](https://github.com/k2-fsa/icefall) and
  [k2](https://github.com/k2-fsa/k2) (Apache-2.0): Zipformer2, the pruned RNN-T loss and ContextGraph.
- The benchmarks use [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench) v2.0 with
  [JSUT](https://sites.google.com/site/shinnosuketakamichi/publication/jsut),
  [JVNV](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvnv_corpus) (CC BY-SA 4.0),
  [JVS](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_corpus) (CC BY-SA 4.0),
  [TEDxJP-10K](https://github.com/laboroai/TEDxJP-10K) (Apache-2.0), [FLEURS](https://huggingface.co/datasets/google/fleurs)
  (CC BY 4.0) and [SpeechBSD](https://github.com/ku-nlp/speechBSD) (CC BY-NC-SA 4.0), are scored with
  [jacer](https://github.com/third-intelligence/jacer) (Apache-2.0), take the other models' figures from
  Haas-ja-v1.5's card where it has them, and compare with the models in the tables, each under its own license.
- The noise benchmark is [asr-ja-noise-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-noise-bench)
  v1.0 (Apache-2.0), on the clips of JSUT, JVNV and JVS, with noise from WHAM!, ESC-50 and UrbanSound8K (CC BY-NC) and
  the Free Music Archive (each track's Creative Commons license).

## License

The code and the weights are under the Apache License 2.0 ([LICENSE](LICENSE)).
