---
license: apache-2.0
language:
- ja
pipeline_tag: automatic-speech-recognition
library_name: chibi-asr-v2
tags:
- speech-recognition
- zipformer
- transducer
- streaming
datasets:
- reazon-research/reazonspeech
- espnet/yodas3.1
metrics:
- cer
---

# chibi-asr-v2

A small streaming Japanese speech recognizer, 25.0M parameters: 16 kHz audio to its display text, written while the
speaker is talking, 320 ms at a time. The same weights also read a whole utterance with full context. Fillers such as
えー and あの can be written or left out, and words a user registers are preferred. The code, the training and the full
benchmarks are in [simulacra-inc/chibi-asr-v2](https://github.com/simulacra-inc/chibi-asr-v2).

## Files

| File | What it is |
|---|---|
| `model.safetensors`, `config.json` | The checkpoint of 0.2.0, float32, for the `chibi_asr_v2` Python package (100.1 MB) |
| `chibi-runtime/chibi-asr-v2-int8.gguf`, `chibi-runtime/chibi-asr-v2-int4.gguf` | [chibi-runtime](https://github.com/simulacra-inc/chibi-runtime)'s files for the browser, converted from 0.2.0: int8 (29.3 MB) and int4 (18.7 MB, less accurate) |

chibi-runtime 0.9.0 and later fetch these files; 0.7.0 and 0.8.0 fetch 0.1.0's from a fixed revision of this repository.

## Use

In Python, with the package of the GitHub repository:

```sh
pip install git+https://github.com/simulacra-inc/chibi-asr-v2
hf download simulacra-inc/chibi-asr-v2 model.safetensors config.json --local-dir chibi-asr-v2
```

```python
import chibi_asr_v2

rec = chibi_asr_v2.load("chibi-asr-v2")
print(rec.recognize(samples, fillers=False).text)   # a whole utterance: 16 kHz float samples in -1..1

s = rec.stream(words=["聖徳太子"])                   # registered words are preferred
for block in blocks:                                # any number of samples at a time
    for text in s.accept(block):                    # the text so far, after each 320 ms chunk
        print(text)
print(s.finish())
```

In the browser, with [chibi-runtime](https://github.com/simulacra-inc/chibi-runtime) 0.9.0 or later, which fetches the
int8 file:

```js
import { load } from "chibi-runtime/asr-v2";

const recognizer = await load("chibi-asr-v2");                  // int8, 29.3 MB, kept in the browser's cache
const stream = recognizer.stream({ fillers: false });
for (const text of stream.accept(samples)) show(text);           // samples: 16 kHz, Float32Array or Int16Array
const text = stream.finish();
```

Natively, with [speech.cpp](https://github.com/nyosegawa/speech.cpp) 0.21.0 or later, which fetches its own files from
[simulacra-inc/chibi-asr-v2-GGUF](https://huggingface.co/simulacra-inc/chibi-asr-v2-GGUF) (0.1.0's, until its next
version):

```sh
speech asr chibi-asr-v2 utterance.wav
```

`recognize` and a stream should be given speech, such as the stretches a voice activity detector finds. Of 240
stretches of 0.5 to 8 s without speech, 40 each of digital silence, white noise at -60 and -40 dBFS and recorded noise
at -50, -35 and -20 dBFS, none of the silence, the white noise or the quietest noise got a text. On the louder noise,
`recognize` wrote one on 12 with beam search of 8 and on 6 with greedy search, and a stream on 14 with either; 0.1.0
wrote on 16 to 106 of the 240.

## Versions

- 0.2.0, January 2027: the predictor looks at four tokens instead of two, so it counts repeated zeros; 0.1.0 wrote
  五千円 as 500円 on the whole utterance. It writes far less on audio without speech and, streaming, leaves fewer short
  words empty. On asr-ja-bench and asr-ja-noise-bench it is within 0.1 points of 0.1.0.
- 0.1.0, December 31, 2026: the first release, at the tag `v0.1.0`.

## Benchmarks

Character error rate on [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench) v2.0 (19,817
utterances from eight sets), scored with [jacer](https://github.com/third-intelligence/jacer) 1.2 as
[Haas-ja-v1.5's card](https://huggingface.co/third-intelligence/Haas-ja-v1.5) scores it: CER strict, the mean over
the sets weighted by their hours, with CER flex in parentheses and CER kana beside it. chibi-asr-v2's settings were
fixed on development sets before it was scored, and its figures are those of the released package 0.2.0, with beam
search of 8 and fillers written. The figures of the models in Haas-ja-v1.5's table, and of its streaming, are from its
card; the others were measured by us, each decoded as its card shows. The GitHub repository has the notes on how each model
was run and the figures in [docs/benchmarks.md](https://github.com/simulacra-inc/chibi-asr-v2/blob/main/docs/benchmarks.md), and every model's results in
[benchmarks/](https://github.com/simulacra-inc/chibi-asr-v2/tree/main/benchmarks).

Streaming:

| Model | Parameters | CER, strict (flex) | CER, kana |
|---|---:|---:|---:|
| [Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5), 0.80 s latency | 629.0M | 5.55 | – |
| **chibi-asr-v2**, about 0.45 s latency | 25.0M | **8.68 (6.45)** | **4.17** |
| [moonshine-streaming-small-ja](https://huggingface.co/moonshine-ai/moonshine-streaming-small-ja) | 112.9M | 9.18 (6.98) | 4.86 |
| [nemotron-3.5-asr-streaming-japanese](https://huggingface.co/Parakeet-Inc/nemotron-3.5-asr-streaming-japanese) | 626.6M | 9.89 (7.42) | 4.44 |
| [moonshine-streaming-tiny-ja](https://huggingface.co/moonshine-ai/moonshine-streaming-tiny-ja) | 27.0M | 10.87 (8.66) | 5.80 |
| [TinyASR ja](https://huggingface.co/TelegramMessenger/TinyASR) | 66.5M | 10.98 (8.69) | 6.28 |

The whole utterance, the open models under 10% and those up to 300M parameters under 11%, one of each family:

| Model | Parameters | CER, strict (flex) | CER, kana |
|---|---:|---:|---:|
| [Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5) | 629.0M | 5.11 (2.97) | 2.13 |
| [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | 2,147.3M | 5.84 (3.53) | 2.46 |
| [KLab-ASR v1.0](https://huggingface.co/TUT-SLP-lab/KLab-ASR-v1.0) | 612.9M | 5.98 (3.65) | 2.73 |
| [Kanaria v1.0](https://huggingface.co/Parakeet-Inc/kanaria) | 263.3M | 6.35 (3.99) | 2.70 |
| [Nemotron 3.5 Transcribe 30B-A4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) | 33,697.1M | 6.59 (4.35) | 3.49 |
| **chibi-asr-v2** | 25.0M | **6.96 (4.74)** | **2.97** |
| [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3) | 1,543.5M | 7.12 (4.89) | 3.35 |
| [Parakeet TDT+CTC 0.6B (ja)](https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja) | 622.5M | 7.15 (3.76) | 2.79 |
| [Granite-Speech 5.0 470m TurboCTC](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc) | 473.0M | 7.15 (4.62) | 3.64 |
| [reazonspeech-k2-v2](https://huggingface.co/reazon-research/reazonspeech-k2-v2) | 159.3M | 7.28 (4.20) | 3.09 |
| [Qwen3-ASR 1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | 2,349.2M | 7.53 (5.21) | 3.55 |
| [Kotoba-Whisper v2.0](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0) | 756.4M | 7.93 (5.64) | 3.74 |
| [FunASR Nano (2512)](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512) | 868.9M | 9.23 (7.07) | 4.93 |
| [japanese-zipformer-base-k2-rs35kh](https://huggingface.co/reazon-research/japanese-zipformer-base-k2-rs35kh) | 96.5M | 10.37 (7.86) | 7.70 |
| [whisper-ja-51M](https://huggingface.co/efwkjn/whisper-ja-51M) | 51.4M | 10.90 (8.53) | 5.70 |

Kanaria's authors' engine, Parapper-ASR, adds 320 ms of silence on each side of an utterance, and the example on its
model card now does the same; with that example we measured 6.15% (flex 3.83%, kana 2.57%). Haas-ja-v1.5's streaming
figure is from its card's figure of results against latency, which gives 5.91% at 0.56 s.

With noise, on [asr-ja-noise-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-noise-bench) v1.0, the
mean CER strict over its 30 noisy conditions is 9.02% streaming and 7.46% on the whole utterance (7.51% and 6.47%
clean), and 14.08% and 10.45% at 0 dB. [docs/benchmarks.md](https://github.com/simulacra-inc/chibi-asr-v2/blob/main/docs/benchmarks.md) compares it there with nine
other models.

## Training data

- [ReazonSpeech v2](https://huggingface.co/datasets/reazon-research/reazonspeech), used under Article 30-4 of the
  Japanese Copyright Act and not redistributed, and the Japanese part of
  [YODAS 3.1](https://huggingface.co/datasets/espnet/yodas3.1) (CC BY 4.0).
- The labels are the transcripts of [Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5)
  (Apache-2.0).
- The noise and music of [MUSAN](https://www.openslr.org/17/) (CC BY 4.0) and the simulated room impulse responses of
  [OpenSLR 28](https://www.openslr.org/28/) (Apache-2.0) were mixed into the training audio.

## License

The weights and the code are under the Apache License 2.0.
