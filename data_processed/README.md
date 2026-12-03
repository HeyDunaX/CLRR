# Processed Dataset: Amis–Mandarin

This directory contains the validated train, validation, and test splits of the **Amis–Mandarin parallel corpus** introduced by [Zheng et al. (2022)](https://aclanthology.org/2022.nlp4dh-1.11/), comprising 5,751 aligned example sentences from an online Central Amis dictionary published by the Indigenous Languages Research and Development Foundation.

| Split | File | Sentence Pairs | Schema |
| :-- | :-- | --: | :-- |
| Train | `amis_mandarin/train.csv` | 4,600 | `source,target` (UTF-8) |
| Validation | `amis_mandarin/validation.csv` | 576 | `source,target` (UTF-8) |
| Test | `amis_mandarin/test.csv` | 575 | `source,target` (UTF-8) |

SHA-256 checksums for the byte-exact splits are recorded in [`amis_mandarin/manifest.json`](amis_mandarin/manifest.json).

## Regenerating from Source Archive

Download `parallel.zip` from the [dataset archive](https://drive.google.com/drive/folders/1W-glGBpCz9R16Oy-P96jdK7YGSVuvdg2) and run:

```bash
python scripts/unpack_parallel_data.py \
  --zip-path parallel.zip \
  --output-dir data_processed/amis_mandarin
```

To prepare your own parallel corpus from a single CSV with columns `amis,chinese,split` (see [`data/amis_chinese.example.csv`](../data/amis_chinese.example.csv)):

```bash
python -m amis_rewire.prepare_data \
  --input-csv path/to/your_corpus.csv \
  --output-dir data_processed/custom_corpus \
  --source-col amis \
  --target-col chinese \
  --split-col split
```
