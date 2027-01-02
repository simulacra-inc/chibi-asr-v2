<!-- Written by benchmarks/table.py from the CSVs in benchmarks/: change those and run it again. -->

# Benchmarks

## asr-ja-bench

Accuracy is the character error rate on [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench)
v2.0 (19,817 utterances from eight sets, 25.6 hours), scored with [jacer](https://github.com/third-intelligence/jacer)
1.2 as [Haas-ja-v1.5's card](https://huggingface.co/third-intelligence/Haas-ja-v1.5) scores it: CER strict weighted
by hours, flex in parentheses, which accepts a word in kanji or in kana, and kana, which compares the readings.
chibi-asr-v2's figures are those of the released package 0.2.0, with beam search of 8 and fillers written, after the
development sets had fixed every setting; greedy search gives 9.02% streaming and 7.18% on the whole utterance. 0.1.0
gave 8.60% and 6.95% with beam search of 8, and [benchmarks/chibi-asr-v2.csv](../benchmarks/chibi-asr-v2.csv) has
every decoding of 0.2.0. The other models' figures are from Haas-ja-v1.5's card where it has them, and those marked †
were run here as their cards show. The whole-utterance table lists the open models under 10% and those up to 300M
parameters under 12%, one model of each family. [benchmarks/](../benchmarks/) has each model's revision and decoding, and
`python benchmarks/table.py --all` prints every model, the cloud APIs included.

<img src="../assets/benchmarks-size.png" alt="CER strict on asr-ja-bench v2.0 against the number of parameters, for the open models under 10%, those up to 300M parameters under 12%, and the cloud APIs" width="920">

### Streaming

| Model | Parameters | CER, strict (flex) | CER, kana |
|---|---:|---:|---:|
| [Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5)<sup>1</sup> | 629.0M | 5.55 | – |
| **chibi-asr-v2** | 25.0M | **8.68 (6.45)** | **4.17** |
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
| **chibi-asr-v2** | 25.0M | **6.96 (4.74)** | **2.97** |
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

## Noise

[asr-ja-noise-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-noise-bench) v1.0 reads 2,500 clips of
JSUT, JVNV and JVS clean and mixed with five noises (cafe, domestic, music, urban and white) at six signal-to-noise
ratios, 31 conditions in all, scored as above. Each ratio below is the mean over the five noises, and the last column
is the mean over the 30 noisy conditions. The other models are those near chibi-asr-v2's accuracy, run here as for
asr-ja-bench, with Kanaria's v1.0 example; Haas-ja-v1.5's figures are from its card, which gives clean, 0 dB and the
mean only. [benchmarks/noise.csv](../benchmarks/noise.csv) has every condition.

<img src="../assets/benchmarks-noise.png" alt="CER strict on asr-ja-noise-bench v1.0 against the signal-to-noise ratio, streaming and on the whole utterance" width="920">

| Model | Parameters | Clean | 0 dB | 5 dB | 10 dB | Mean with noise |
|---|---:|---:|---:|---:|---:|---:|
| *Streaming* | | | | | | |
| **chibi-asr-v2** | 25.0M | 7.51 | 14.08 | 9.49 | 8.15 | 9.02 |
| nemotron-3.5-asr-streaming-japanese | 626.6M | 9.00 | 18.84 | 12.63 | 10.52 | 11.69 |
| TinyASR ja | 66.5M | 9.41 | 19.65 | 12.50 | 10.43 | 11.87 |
| moonshine-streaming-small-ja | 112.9M | 8.32 | 25.19 | 13.65 | 10.23 | 12.88 |
| moonshine-streaming-tiny-ja | 27.0M | 9.98 | 33.48 | 17.95 | 12.68 | 15.82 |
| *Whole utterance* | | | | | | |
| Haas-ja-v1.5 | 629.0M | 4.52 | 6.35 | – | – | 5.07 |
| Kanaria v1.0 | 263.3M | 5.51 | 9.42 | 6.94 | 6.22 | 6.68 |
| reazonspeech-k2-v2 | 159.3M | 7.07 | 9.57 | 7.51 | 6.89 | 7.33 |
| **chibi-asr-v2** | 25.0M | 6.47 | 10.45 | 7.76 | 6.95 | 7.46 |
| Parakeet TDT+CTC 0.6B (ja) | 622.5M | 7.49 | 9.25 | 7.78 | 7.40 | 7.72 |
| Whisper large-v3 | 1,543.5M | 5.96 | 14.09 | 9.26 | 8.01 | 8.70 |
