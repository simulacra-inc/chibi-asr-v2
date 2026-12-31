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

chibi-asr-v2 writes what a speaker says while they are talking: it reads the audio 320 ms at a time and gives the text
so far after each chunk. The same weights also read a whole utterance at once, with full context. Fillers such as えー
and あの can be written or left out, and words a user registers, such as names, are preferred. Noise, music and
reverberation were mixed into its training audio. It succeeds [chibi-asr](https://github.com/simulacra-inc/chibi-asr)
with another network, a Zipformer transducer, and writes the display text only, without the reading in kana.

The weights are on Hugging Face at [simulacra-inc/chibi-asr-v2](https://huggingface.co/simulacra-inc/chibi-asr-v2).

## Benchmarks

Accuracy is the character error rate on [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench)
v2.0 (19,817 utterances from eight sets, 25.6 hours), scored with [jacer](https://github.com/third-intelligence/jacer)
1.2 as [Haas-ja-v1.5's card](https://huggingface.co/third-intelligence/Haas-ja-v1.5) scores it: CER strict, the mean
over the sets weighted by their hours, with flex in parentheses, which accepts a word in kanji or in kana, and kana,
which compares the readings. The development sets fixed chibi-asr-v2's decodings and every other setting before it
was scored, and its figures are those of the released package: beam search with 8 candidates and fillers written.
Streaming, it reads 320 ms at a time and writes the text as the speaker talks; on the whole utterance, it reads all of
it with full context. Greedy search, whose joiner costs an eighth of beam search's, gives 8.99% streaming and 7.17% on
the whole utterance.

The other models' figures come from Haas-ja-v1.5's card where its table has them. The Japanese models it leaves out
were run here (†), each decoded as its card shows at a pinned revision; Parakeet TDT-CTC 0.6B ja and Kanaria's v1.0
example, run the same way, came within 0.02 points of Haas's figures. Each model's sets, revision and decoding are in
[benchmarks/](benchmarks/), and `python benchmarks/table.py` prints the tables below from them.

The first figure sets the accuracy against the model size for well-known models under 12% and for each company's most
accurate cloud API; the other two figures show every streaming model and every open model up to 300M parameters.

<img src="assets/benchmarks-size.png" alt="CER strict on asr-ja-bench v2.0 against the number of parameters, for well-known models under 12% and the cloud APIs" width="920">

<table><tr>
<td><img src="assets/benchmarks-streaming.png" alt="CER strict of streaming models on asr-ja-bench v2.0, by model size" width="460"></td>
<td><img src="assets/benchmarks-whole.png" alt="CER strict of open models up to 300M parameters on the whole utterance, by model size" width="460"></td>
</tr></table>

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
| MAI-Transcribe 2.5, Microsoft AI | API | 4.59 (2.43) | 1.82 |
| MAI-Transcribe 2, Microsoft AI | API | 4.59 (2.49) | 1.81 |
| Scribe v3, ElevenLabs | API | 4.96 (2.83) | 2.12 |
| [Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5) | 629.0M | 5.11 (2.97) | 2.13 |
| Scribe v2, ElevenLabs | API | 5.37 (3.21) | 2.50 |
| Gemini 3.1 Pro (Preview), Google | API | 5.47 (3.20) | 2.40 |
| [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | 2.15B | 5.84 (3.53) | 2.46 |
| Chirp 3, Google | API | 5.88 (3.62) | 2.68 |
| [KLab-ASR v1.0](https://huggingface.co/TUT-SLP-lab/KLab-ASR-v1.0) | 0.6B | 5.98 (3.65) | 2.73 |
| [Haas-ja-v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0) | 615.8M | 6.00 (3.69) | 2.72 |
| GPT-Transcribe, OpenAI | API | 6.07 (3.75) | 2.57 |
| Gemini Transcribe 1, Google | API | 6.30 (4.12) | 3.11 |
| [Kanaria v1.0](https://huggingface.co/Parakeet-Inc/kanaria)<sup>5</sup> | 263.3M | 6.35 (3.99) | 2.70 |
| Universal-3.5 Pro, AssemblyAI | API | 6.44 (4.15) | 2.72 |
| Voxtral Small Transcribe 3, Mistral | API | 6.50 (4.31) | 3.13 |
| Gemini 3.5 Transcribe, Google | API | 6.51 (4.37) | 3.35 |
| Universal-3.6 Pro, AssemblyAI | API | 6.58 (4.35) | 2.85 |
| [Nemotron 3.5 Transcribe 30B-A4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) | 33.70B | 6.59 (4.35) | 3.49 |
| Voxtral Mini Transcribe 3, Mistral | API | 6.81 (4.65) | 3.34 |
| **chibi-asr-v2** | 25.0M | **6.95 (4.73)** | **3.02** |
| GPT-4o Transcribe, OpenAI | API | 6.99 (4.78) | 3.80 |
| [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3) | 1.54B | 7.12 (4.89) | 3.35 |
| [Parakeet TDT+CTC 0.6B (ja)](https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja) | 622.5M | 7.15 (3.76) | 2.79 |
| [Granite-Speech 5.0 470m TurboCTC](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc) | 473.0M | 7.15 (4.62) | 3.64 |
| [reazonspeech-k2-v2](https://huggingface.co/reazon-research/reazonspeech-k2-v2)† | 159.3M | 7.28 (4.20) | 3.09 |
| [Granite-Speech 5.0-2b](https://huggingface.co/ibm-granite/granite-speech-5.0-2b) | 2.31B | 7.41 (4.82) | 3.34 |
| Fish Audio Transcribe 1, Fish Audio | API | 7.52 (5.20) | 3.58 |
| [Qwen3-ASR 1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | 2.35B | 7.53 (5.21) | 3.55 |
| [Kotoba-Whisper v2.0](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0) | 756.4M | 7.93 (5.64) | 3.74 |
| [Cohere Transcribe 2.0 nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | 456.0M | 8.12 (5.03) | 3.30 |
| Nova-3, Deepgram | API | 8.14 (5.80) | 4.33 |
| [Kotoba-Whisper bilingual v1.0](https://huggingface.co/kotoba-tech/kotoba-whisper-bilingual-v1.0) | 756.4M | 8.36 (6.04) | 4.01 |
| Sarashina 3.2 ASR, SB Intuitions | API | 8.42 (6.14) | 4.76 |
| Gemini 3.7 Flash, Google | API | 8.69 (6.44) | 5.72 |
| [Whisper large-v3 turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | 808.9M | 8.79 (6.54) | 4.84 |
| [FunASR Nano (2512)](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512) | 0.8B | 9.23 (7.07) | 4.93 |
| [reazonspeech-nemo-v2](https://huggingface.co/reazon-research/reazonspeech-nemo-v2)† | 619.2M | 9.71 (5.20) | 3.37 |
| [Qwen3-ASR 0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) | 938.0M | 9.77 (7.45) | 4.93 |
| [japanese-zipformer-base-k2-rs35kh](https://huggingface.co/reazon-research/japanese-zipformer-base-k2-rs35kh)† | 96.5M | 10.37 (7.86) | 7.70 |
| [whisper-ja-51M](https://huggingface.co/efwkjn/whisper-ja-51M)† | 51.4M | 10.90 (8.53) | 5.70 |
| [TinyASR ja](https://huggingface.co/TelegramMessenger/TinyASR)† | 66.5M | 11.07 (8.80) | 6.47 |
| Grok STT 2.0, SpaceXSI | API | 11.14 (9.06) | 7.87 |
| [chibi-asr 0.1.0](https://huggingface.co/simulacra-inc/chibi-asr)† | 27.7M | 11.94 (9.35) | 6.41 |
| [japanese-hubert-base-k2-rs35kh](https://huggingface.co/reazon-research/japanese-hubert-base-k2-rs35kh)† | 98.4M | 12.41 (8.26) | 6.83 |
| [nemotron-3.5-asr-streaming-0.6b, offline](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)†<sup>6</sup> | 638.0M | 12.85 (10.66) | 7.27 |
| [japanese-wav2vec2-base-rs35kh](https://huggingface.co/reazon-research/japanese-wav2vec2-base-rs35kh)† | 96.7M | 13.82 (10.75) | 8.48 |
| [moonshine-base-ja](https://huggingface.co/moonshine-ai/moonshine-base-ja)† | 61.5M | 14.90 (10.98) | 8.34 |
| [moonshine-tiny-ja](https://huggingface.co/moonshine-ai/moonshine-tiny-ja)† | 27.1M | 15.24 (12.08) | 8.61 |
| [whisper-ja-22M](https://huggingface.co/efwkjn/whisper-ja-22M)† | 21.8M | 15.39 (13.12) | 8.30 |
| [whisper-small](https://huggingface.co/openai/whisper-small)† | 241.7M | 17.46 (15.06) | 10.49 |
| [whisper-small-ja](https://huggingface.co/vumichien/whisper-small-ja)† | 241.7M | 23.27 (20.21) | 15.86 |
| [kodama-ja-streaming-small](https://huggingface.co/ayousanz/kodama-ja-streaming-small)†<sup>7</sup> | 140.1M | 24.60 (21.64) | 17.93 |
| [whisper-base](https://huggingface.co/openai/whisper-base)† | 72.6M | 37.62 (35.00) | 25.44 |
| [whisper-tiny](https://huggingface.co/openai/whisper-tiny)†<sup>8</sup> | 37.8M | 58.81 (56.14) | 43.54 |

† Measured here; the other models' figures are from Haas-ja-v1.5's card.

1. From the figure of streaming results on Haas-ja-v1.5's card, at its default algorithmic latency of 0.80 s (a 160 ms chunk and 640 ms of right context); it gives 5.91% at 0.56 s, the shortest it shows, and no flex or kana. By the same measure chibi-asr-v2's latency is about 0.45 s: a 320 ms chunk and the 130 ms its convolutions read to the right of it.
2. Measured with a Python port of Parapper-ASR's offline path (v0.6.0), not with Parapper-ASR itself.
3. The final text of the library's live session, which reads the open sentence again with full context as it goes.
4. The text chibi-asr 0.1.0 writes while the speaker talks, before it reads the whole utterance again.
5. Kanaria's figures are Haas-ja-v1.5's. Its authors' engine, Parapper-ASR, adds 320 ms of silence on each side of an utterance, and the example on its model card now does the same; with that example we measured 6.15% (flex 3.83%, kana 2.57%).
6. The card's offline example, whose attention stays chunked with 320 ms of lookahead.
7. The card's example on the whole utterance (the card gives no code for streaming), which stops at 6.5 tokens per second of audio and so cuts some texts short.
8. Whisper tiny and base often repeat a sound until their token limit.

### Fillers

Six fillers have tokens of their own: えー、, あの、, あのー、, えっと、, えーと、 and ええと、. With fillers left out, the
recognizer drops these tokens, and the text reads as if they had not been said. The labels gave a filler its token
only where it could be removed cleanly, so the model sometimes writes a filler in ordinary characters instead, mostly
while streaming. Left out too is such a filler where its token could stand: at the start of the text or after 、, 。, ？
or ！, followed by its own 、. With fillers left out, beam search of 8 gives 8.81% streaming and 7.16% on the whole
utterance, against 8.60% and 6.95% with them written.

### Registered words

A registered word gets a bonus for each of its characters while a hypothesis of beam search spells it, as icefall's
ContextGraph gives one, and a hypothesis that leaves the word halfway loses what it got. It was checked on the two
development sets, with the proper nouns of their references registered (200 words for Common Voice 17 and 110 for
Lux). Streaming with beam search of 8, the share of those words in the references that the text also had rose from
70.0% to 84.8% on Common Voice 17 and from 72.2% to 91.0% on Lux, and CER fell from 17.59% to 17.24% and from 12.24% to
11.75%. With only the other set's words registered, none of which are spoken, CER rose from 17.59% to 17.74% and from
12.24% to 12.32%: a registered word that was not said is sometimes written where something sounds like it, short words
of two or three characters more often than longer ones. The bonus, 1.5 a character for beam search of 8 and 1.0 for 4,
was chosen on these same sets, so its effect on other words and audio may be smaller.

## Architecture

<p align="center"><img src="assets/architecture.png" alt="The network of chibi-asr-v2" width="900"></p>

The audio becomes an 80-bin log-mel spectrogram every 10 ms, and three convolutions and a ConvNeXt block shorten it to
a frame every 20 ms. A causal Zipformer encoder reads it in six stacks of two layers, each stack at its own frame rate,
from a frame every 20 ms to one every 160 ms, and gives a frame every 40 ms. The transducer's joiner combines each frame
with a stateless predictor, which looks at the last two tokens written, into scores for 4,935 tokens: 4,927 characters,
a blank, an unknown token and the six fillers. The search writes tokens from those scores, with greedy search or beam
search; it also adds the bonus of registered words, and it leaves the filler tokens out when asked.

Streaming, the encoder reads 320 ms chunks, and its attention sees the chunk and the 2.56 s before it while its
convolutions see only the chunk and the past; the first text comes after 465 ms of audio. On a whole utterance it reads
everything at once with full context. One model was trained for both, with chunks of 320 ms, 640 ms, 1.28 s and the
whole utterance. Training read batches of utterances of about the same length, so all but the longest of a batch ended
in padding that attention leaves out. On a whole utterance the encoder therefore also reads 80 ms of such padding after
it, which lowered the CER of the development sets by 0.2 to 0.5 points and adds about 1.5% to the encoder's work on a
5 s utterance.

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
`config.json` gives the value of each one left out: the blank penalty chosen for each beam and mode on the
development sets, and the bonus of registered words. Beam search may still change its last words with later chunks;
greedy search only adds to the text, and its joiner costs an eighth of beam search's.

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
as code.

The audio is [ReazonSpeech v2](https://huggingface.co/datasets/reazon-research/reazonspeech), and from the third epoch
also the Japanese part of [YODAS 3.1](https://huggingface.co/datasets/espnet/yodas3.1). The labels are
[Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5)'s transcripts of that audio in its verbatim
style, which keeps fillers. Where its intended style, which leaves them out, equals the verbatim text without its
fillers, those fillers became filler tokens; elsewhere they stayed ordinary characters.

The augmentation runs on the GPU: speed and volume, silence before and after the speech, noise and music from MUSAN,
simulated rooms, computed reverberation, synthetic noise, the speech of other utterances, a limited band and
SpecAugment. With all of it from the first step, the transducer kept writing only blanks, so the training began
without augmentation and raised its strength over the steps that followed. The loss is k2's pruned RNN-T loss with an
auxiliary CTC loss of weight 0.2, and each batch takes one of the four chunk sizes, with 1.28 s, 2.56 s, 5.12 s or all
of the past as left context.

It trained for six epochs on six AWS g6e.xlarge instances, an NVIDIA L40S each, and ended on December 31, 2026, at step
131,723, having seen about 220,000 hours of audio. Every choice after that was made on two development sets, 1,024
utterances of Common Voice 17's development set and 424 of the Lux Japanese Speech Corpus, clean and with noise and
rooms, some of which the training never heard: the released weights are the average from the end of the fifth epoch to the end of
the sixth, and each beam's blank penalties for streaming and for the whole utterance are those that gave the lowest
CER on the clean sets. asr-ja-bench was scored after all of them were fixed.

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

## License

The code and the weights are under the Apache License 2.0 ([LICENSE](LICENSE)).
