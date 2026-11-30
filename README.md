# [WORK IN PROGRESS]
## Project idea

1) Train small encoder-decoder transformer (circa 60M parameters) on fr-de data.
2) Evaluate it-de and fi-de on pre-trained.
3) Fine-tune (LoRA) on 100, 1k, 10k, 100k samples.
4) Fine-tune (full) on 100, 1k, 10k, 100k samples.
5) Full train on it-de and fi-de.
6) Comparison pre-trained no fine-tuning, full trained, fine-tuning (LoRA), fine-tuning (full).
7) Measure retention on fr-de and es-de after fine-tuning.
