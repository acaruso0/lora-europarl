## Project idea

1) Train small encoder-decoder transformer (circa 60M parameters) on fr-de and es-de data.
2) Evaluate it-de on pre-trained.
3) Fine-tune (LoRA) on 100, 1k, 10k, 100k samples.
4) Fine-tune (full) on 100, 1k, 10k, 100k samples.
5) Train on it-de.
6) Comparison pre-trained no fine-tuning, fine-tuning (LoRA), fine-tuning (full), training (full).
7) Measure retention on fr-de and es-de after fine-tuning.
8) Fine-tune (LoRA) on hu-de and compare with it-de results. 
