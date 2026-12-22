# DermBoost: Do Expert Concept Annotations Still Matter for Skin Lesion Classification in the Foundation Model Era?

Official code for **DermBoost** (IEEE EMBC 2027, under review).

Dermatologist-annotated morphological concepts (plaque, crust, erythema, ...) make skin lesion classifiers interpretable, but they are costly to collect. Vision-language foundation models such as [MONET](https://huggingface.co/suinleelab/monet) can now score the same concepts automatically. DermBoost asks whether expert annotations still add value once a strong image embedding is available.

## Method

DermBoost is an interpretable gradient-boosted tree framework (XGBoost) that fuses three views of a lesion:

- **S**: 48 expert concept labels from SkinCon;
- **C**: MONET zero-shot scores of the same concepts;
- **I**: frozen image embeddings.

All views share one model and protocol (S, C, I, S+I, C+I, and binarized MONET scores as an ablation). Contributions are ranked by total gain and mean absolute SHAP value.

## Findings

3,219 Fitzpatrick17k lesions with SkinCon annotations, repeated 5-fold cross-validation, two paired tests.

- **Alone, MONET scores beat expert labels**: +5.9 balanced-accuracy points and +9.5 malignancy-AUC points for three-class classification (both p < 0.01).
- **Fused with the image, only expert concepts help**: S+I gains +1.9 points over the image alone, better in 15 of 15 folds (p = 0.012). The gain from MONET scores is smaller and not significant under the corrected test.
- **Expert and foundation-model concepts are not interchangeable**: MONET scores are computed from the image, so most of their information is already in the embedding; expert labels are weak alone but carry information that the embedding lacks.

## Repository structure

```
DermBoost/
├── B01_data.ipynb          # 1. merge SkinCon and Fitzpatrick17k, cleaning, labels, folds
├── B02_features.ipynb      # 2. frozen image embeddings and MONET concept scores
├── B03_boosting.ipynb      # 3. main experiments: S, C, I, S+I, C+I with XGBoost
├── B04_scaling.ipynb       # 4. effect of the number of annotated lesions
├── B05_analysis.ipynb      # 5. gain and SHAP attribution, analysis by skin type
├── B06_figures.ipynb       # 6. paper figures
├── B06_figures_2.ipynb     # 6b. additional figures
├── B07_cv_power.ipynb      # 7. repeated cross-validation and corrected paired tests
├── data_boost/             # generated: cleaned tables, folds, features (not tracked)
├── results_boost/          # generated: CSV, LaTeX tables
└── figures_boost/          # generated figures (PDF + PNG)
```

Run the notebooks in order.

## Requirements

```bash
conda create -n dermboost python=3.11 -y && conda activate dermboost
pip install torch transformers          # feature extraction only (B02)
pip install -r requirements.txt
```

Image and concept features are extracted once on a GPU (tested on an NVIDIA RTX 5070); all boosting experiments run on CPU.

## Data

No images or annotations are redistributed here. Request [Fitzpatrick17k](https://github.com/mattgroh/fitzpatrick17k) and [SkinCon](https://skincon-dataset.github.io/) from their authors and place them next to the notebooks:

```
DermBoost/
├── images/                 # Fitzpatrick17k images
├── fitzpatrick17k.csv      # Fitzpatrick17k labels
├── image.csv               # SkinCon concept annotations
└── models/                 # MONET and other encoders from Hugging Face
```

## Citation

```bibtex
@inproceedings{huang2027dermboost,
  title     = {DermBoost: Do Expert Concept Annotations Still Matter for Skin Lesion Classification in the Foundation Model Era?},
  author    = {Huang, Cheng},
  booktitle = {Under review},
  year      = {2027}
}
```

## License

Code is released for research use. The datasets and pretrained encoders keep their own licenses.
