# Brain Tumor MRI Classification on BRISC 2025

Final project for INS3155 Computer Vision, VNU International School.

A step-wise study of brain tumor MRI classification (glioma, meningioma, pituitary, no tumor). It goes from a CNN trained from scratch, through ResNet50 transfer learning and fine-tuning, to an attention-enhanced ResNet50 + CBAM. Grad-CAM explanations are evaluated quantitatively against expert tumour masks.

**Live demo:** https://brain-tumor-mri-gradcam.streamlit.app/ (open **Diagnose**, choose *Upload* and drop a brain MRI slice).

## Data
- **BRISC 2025**: [Kaggle](https://www.kaggle.com/datasets/briscdataset/brisc2025), [paper](https://arxiv.org/abs/2506.14318). Used for train, validation and test, with tumour masks.
- **Brain Tumor MRI Dataset (Nickparvar)**: [Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset). Used only as an external test set, after removing near-duplicates of BRISC training images.

The data is not stored in this repository. `notebooks/00_BRISC_Data_Setup.ipynb` downloads it and creates the fixed splits.

## Repository structure
```
notebooks/   Google Colab notebooks
  00_BRISC_Data_Setup.ipynb          download data, leakage audit (pHash), fixed splits
  01_Ladder_Steps_0_to_4.ipynb       train steps 0-4 of the ladder
  02_EfficientNetB0_Comparison.ipynb EfficientNetB0 fine-tuned, with and without CBAM
  03_Evaluate_GradCAM_Errors.ipynb   Grad-CAM vs masks, error analysis, cross-dataset test, FLOPs/FPS
  run_outputs/                       the same notebooks as they were run on Colab (NVIDIA L4), with outputs
    00_data_setup_run.ipynb               data download, audit and splits
    01a_ladder_steps0-4_first_run.ipynb   steps 0-4, 5 seeds (step 0 here is the first run, see below)
    01b_step0_rerun_es_from_epoch10.ipynb step 0 re-run with EarlyStopping from epoch 10 (reported)
    02_effnet_run.ipynb                   EfficientNetB0 frozen / fine-tuned / + CBAM, 5 seeds
    03a_evaluation_run.ipynb              Grad-CAM, errors, cross-dataset test, tables
    03b_efficiency_rerun_T4.ipynb         FLOPs, ms/image and FPS re-measured on a compiled graph (Tesla T4)
src/         shared code (data, models, gradcam, metrics, plots, train)
app/         Streamlit web interface (app.py + pages/, demo samples in app/samples/)
results/     metrics_<model>_seed<k>.json (one file per model and seed, test-set numbers)
  tables/            tables used in the report (ablation, seeds, per-class, errors, cross-dataset)
  figures/           figures used in the report and the app
  legacy_step0_es0/  first step-0 run (EarlyStopping from epoch 0), kept for transparency
  brisc_splits.csv, nickparvar_cross_test_clean.csv, data_audit_summary.json   fixed splits and audit
report/      LaTeX report
models/      trained .keras files (not in git; download from Google Drive)
```

The first step-0 run stopped seed 1 at epoch 6 (test accuracy 0.311), because the validation loss of a CNN trained from scratch swings strongly in the first epochs. Step 0 was re-run with `EarlyStopping(start_from_epoch=10)`; the report uses the re-run and mentions the first run.

## How to run
### 1. Training and evaluation (Google Colab, GPU)
1. Put the `src/` folder in Google Drive under `MyDrive/CV_Final_BrainTumor/src/`
   (or set `REPO_URL` in the first cell of each notebook to clone this repository).
2. Run the notebooks in order: `00` → `01` → `02` → `03` (**Runtime → Run all**).
   Each notebook mounts Google Drive and writes to `MyDrive/CV_Final_BrainTumor/`:
   `brisc_splits.csv`, `results/` and `models/`.
3. `SEEDS = [0]` runs one seed; set `SEEDS = [0, 1, 2, 3, 4]` for the five-seed study.
   With `SKIP_DONE = True` a notebook can be re-run after a disconnect and continues where it stopped.

### 2. Web interface (local)
1. `results/` is already in the repository. The two demo models are downloaded automatically into
   `models/` the first time the app starts (about 190 MB):
   [step4_seed0.keras](https://drive.google.com/file/d/1J5ux4JJalgiflUU3XlXJf68Y6SkI1Ou9/view) (proposed model) and
   [step2_seed0.keras](https://drive.google.com/file/d/1X5PbSmdoJ_VtDAusxabls1MMI46VvEid/view) (comparison).
   Other `.keras` files can be copied into `models/` by hand.
2. Install and start:
   ```bash
   python -m venv venv
   venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
   pip install -r app/requirements.txt
   streamlit run app/app.py         # opens http://localhost:8501
   ```
3. **Diagnose** page: choose *Upload*, drop a brain MRI slice (JPG/PNG). The app shows the predicted
   class, the probability of each class and the Grad-CAM overlay.

### 3. Deploy on Streamlit Cloud
1. Push the repository to GitHub (models are not in git).
2. On [share.streamlit.io](https://share.streamlit.io) choose **Create app → Deploy a public app from GitHub**,
   the repository, branch `main` and main file `app/app.py`. Under *Advanced settings* choose Python 3.12.
3. Streamlit Cloud installs `app/requirements.txt`. The demo models are downloaded from the Google Drive
   links above on the first start.

## Team
| Name | Student ID | Contribution |
|---|---|---|
| Tống Khánh Ly | 23071036 | TBD |
| TBD | TBD | TBD |
| TBD | TBD | TBD |

*This tool is a course project for research and education only. It is not a medical device and must not be used for clinical diagnosis.*
