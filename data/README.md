# Dataset Acquisition & Validation — PneumoniaMNIST (MedMNIST v2)

## Official Metadata
- **Dataset:** PneumoniaMNIST (MedMNIST v2)
- **Original Provider:** MedMNIST / Kermany et al. pediatric chest X-ray benchmark
- **Official URL:** https://medmnist.com/
- **License:** CC BY 4.0
- **Intended Use:** Educational and research prototype only (not for clinical diagnosis)
- **Image Format:** 224x224 RGB (`size=224` via official `medmnist` Python API)
- **Label Mapping:** `0 = Normal`, `1 = Pneumonia`

## Official Acquisition (Automatic, Cached)
Install `medmnist` and download automatically into a configurable local directory (no credentials required):
```bash
python -c "import medmnist; from medmnist import PneumoniaMNIST; PneumoniaMNIST(split='train', download=True, size=224, root='data/raw')"
```

## Verified Split Counts (`clean_val_v2`)
- **Train:** 4,708 images
- **Deduplicated Validation (`clean_val`):** 516 images (8 exact MD5 duplicates overlapping with Train were removed)
- **Held-Out Test:** 624 images

## Known Limitations
- Patient-level IDs are not published in PneumoniaMNIST; MD5 deduplication eliminates exact duplicate images across splits but cannot guarantee patient-level independence beyond the official benchmark split.
- Binary pediatric chest X-ray classification only; not clinically validated.
