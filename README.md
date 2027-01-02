<p align="center"><img src="assets/banner.png" alt="chibi-asr-v2" width="768"></p>

<p align="center">A small streaming Japanese speech recognizer: 16 kHz audio to its display text, 320 ms at a time.</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> · <a href="#install">Install</a> · <a href="#quick-start">Quick start</a> · <a href="#in-the-browser">In the browser</a> · <a href="#training">Training</a>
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

On [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench) v2.0, scored with
[jacer](https://github.com/third-intelligence/jacer) 1.2 as
[Haas-ja-v1.5's card](https://huggingface.co/third-intelligence/Haas-ja-v1.5) scores it, chibi-asr-v2's character
error rate (CER strict) is 8.68% streaming and 6.96% on the whole utterance, with beam search of 8 and fillers
written. Of the models compared, every open model more accurate in the same mode has at least ten times its
parameters: streaming, only Haas-ja-v1.5 (629.0M, with 0.80 s of latency; chibi-asr-v2 has about 0.45 s), and on the
whole utterance the smallest of them is Kanaria v1.0 (263.3M).

<img src="assets/benchmarks-size.png" alt="CER strict on asr-ja-bench v2.0 against the number of parameters, for the open models under 10%, those up to 300M parameters under 12%, and the cloud APIs" width="920">

With noise, on [asr-ja-noise-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-noise-bench) v1.0, its
error is the lowest of the five streaming models compared in each of the 31 conditions: clean, and five noises at six
signal-to-noise ratios.

<img src="assets/benchmarks-noise.png" alt="CER strict on asr-ja-noise-bench v1.0 against the signal-to-noise ratio, streaming and on the whole utterance" width="920">

[docs/benchmarks.md](docs/benchmarks.md) has the tables, their notes and how each model was run.

## Fillers and registered words

Six fillers have tokens of their own: えー、, あの、, あのー、, えっと、, えーと、 and ええと、. Left out, these tokens are
dropped, and so is one of them spelled in ordinary characters where a token could stand: at the start of the text,
after a dropped filler, or after 、, 。, ？ or ！.

A registered word gets a bonus for each of its characters while a hypothesis of beam search spells it, as icefall's
ContextGraph gives one. With the proper nouns of the development sets registered, the share of them written,
streaming with beam search of 8, rose from 68.6% to 84.1% on Common Voice 17 and from 70.7% to 91.0% on Lux. A word
that is registered but not said is sometimes written where something sounds like it: with only the other set's words
registered, CER rose by 0.23 points on Common Voice 17 and fell by 0.07 on Lux.

## Architecture

<p align="center"><img src="assets/architecture.png" alt="The network of chibi-asr-v2" width="900"></p>

The audio becomes an 80-bin log-mel spectrogram every 10 ms, and three convolutions and a ConvNeXt block shorten it to
a frame every 20 ms. A causal Zipformer encoder reads it in six stacks of two layers, each stack at its own frame rate,
from a frame every 20 ms to one every 160 ms, and gives a frame every 40 ms. The transducer's joiner combines each frame
with a stateless predictor, which looks at the last four tokens written, into scores for 4,935 tokens: 4,927 characters,
a blank, an unknown token and the six fillers. The search writes tokens from those scores, with greedy search or beam
search; it also adds the bonus of registered words, and it leaves the filler tokens out when asked.

Streaming, the encoder reads 320 ms chunks, and its attention sees the chunk and the 2.56 s before it; the first text
comes after 465 ms of audio. On a whole utterance it reads everything at once, followed by 80 ms of padding that
attention leaves out, as the shorter utterances of a training batch end; this lowered the development sets' CER by 0.2
to 0.5 points. One model was trained for both, with chunks of 320 ms, 640 ms, 1.28 s and the whole utterance.

## Versions

- 0.2.0, January 2027: the predictor looks at four tokens instead of two, so it counts repeated zeros. 0.1.0 wrote
  五千円 as 500円 on the whole utterance: of 35 synthesized sentences with a number, it wrote the number's value in 16
  with greedy search and 23 with beam search of 8 on the whole utterance, and 0.2.0 in all 35, streaming and on the
  whole utterance, with greedy search and with beam search of 8. It writes far less on audio without speech and, streaming, leaves fewer short
  words empty. On asr-ja-bench and asr-ja-noise-bench it is within 0.1 points of 0.1.0, better on the whole utterance
  with noise and 0.08 to 0.10 points worse streaming with beam search of 8.
- 0.1.0, December 31, 2026: the first release, tagged `v0.1.0` here and on Hugging Face.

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
detector finds. Of 240 stretches of 0.5 to 8 s without speech, 40 each of digital silence, white noise at -60 and
-40 dBFS and recorded noise at -50, -35 and -20 dBFS, none of the silence, the white noise or the quietest noise got
a text. On the louder noise, `recognize` wrote one on 12 with beam search of 8 and on 6 with greedy search, and a
stream on 14 with either; 0.1.0 wrote on 16 to 106 of the 240.

## Command line

```sh
uv run chibi-asr-v2 recognize runs/base a.wav                          # the whole utterance
uv run chibi-asr-v2 recognize runs/base a.wav --stream --partial       # 320 ms at a time, printing each change
uv run chibi-asr-v2 recognize runs/base a.wav --words words.txt --no-fillers
```

The audio is 16 kHz mono WAV of 16 bits. `--beam`, `--blank-penalty` and `--word-score` set the search, and
`--words` reads a file of words to prefer, one a line. `chibi-asr-v2 convert` made the released folder from the
training checkpoint.

## In the browser

[chibi-runtime](https://github.com/simulacra-inc/chibi-runtime) 0.7.0 and later run chibi-asr-v2 in a page as
WebAssembly, on one thread, from an int8 file under `chibi-runtime/` of the Hugging Face repository, each version at a
fixed revision: 0.9.0 and later fetch 0.2.0's file, 0.7.0 and 0.8.0 fetch 0.1.0's. int8 changes some texts (15 of the
19 clips of chibi-runtime's check streamed the same text as this package in float32), and a stream takes 40 MB for
audio of any length. chibi-runtime 0.9.0 also trains a LoRA for a user's words in the page, which `load` adds into the
model:

```js
import { load } from "chibi-runtime/asr-v2";

const recognizer = await load("chibi-asr-v2");                  // int8, 29.3 MB, kept in the browser's cache
const stream = recognizer.stream({ fillers: false });
for (const text of stream.accept(samples)) show(text);           // samples: 16 kHz, Float32Array or Int16Array
const text = stream.finish();
```

## With speech.cpp

[speech.cpp](https://github.com/nyosegawa/speech.cpp) 0.21.0 and later run chibi-asr-v2 natively on macOS, Linux and
Windows, on the CPU or a GPU, from the GGUF files of
[simulacra-inc/chibi-asr-v2-GGUF](https://huggingface.co/simulacra-inc/chibi-asr-v2-GGUF), which are 0.1.0's until
speech.cpp's next version:

```sh
speech asr chibi-asr-v2 utterance.wav                     # the whole utterance
speech asr chibi-asr-v2 --live --vad silero-vad           # the microphone
```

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

0.2.0's weights come from two fine-tunes of 0.1.0's on the same instances, in January 2027. The first widened the
predictor from two tokens to four, its new weights starting at zero, and trained only the predictor and the joiner for
8,000 steps. The second trained the whole network for 7,000 more steps, with eight shards held out. In it, 3% of the
rows were replaced by digital silence, white noise or MUSAN's noise under an empty label. The quiet audio before and
after the speech was cut from every row of six labels or fewer and from a fifth of the others, and the short rows came
four times as often. Each fine-tune's weights are the average of its second half. The blank penalties were chosen
again on the development sets; streaming, they stay above the lowest CER's, which left many short words empty. Besides
the development sets, the new weights were checked on 35 synthesized sentences with numbers, 200 synthesized words,
273 short utterances of the held-out shards and the 240 stretches without speech, and then asr-ja-bench and
asr-ja-noise-bench were scored once more.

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
  Haas-ja-v1.5's card where it has them, and compare with the models of [docs/benchmarks.md](docs/benchmarks.md), each under its own license.
- The noise benchmark is [asr-ja-noise-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-noise-bench)
  v1.0 (Apache-2.0), on the clips of JSUT, JVNV and JVS, with noise from WHAM!, ESC-50 and UrbanSound8K (CC BY-NC) and
  the Free Music Archive (each track's Creative Commons license).

## License

The code and the weights are under the Apache License 2.0 ([LICENSE](LICENSE)).
