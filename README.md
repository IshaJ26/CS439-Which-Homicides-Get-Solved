# Which Homicides Get Solved?
## Modeling and Auditing Case Clearance Across the United States

**CS 439: Introduction to Data Science | Rutgers University | Fall 2026**

**Link to the dataset and video:** https://drive.google.com/drive/folders/1d-1FVRwQCJUqPI7DdA2aCr2mSkJIduyN?usp=sharing

**Authors:** Isha Jain, Reeya Singh, Shrika Yeddula


## 1. Project overview

This project examines how incident characteristics, law enforcement agency caseloads, and community characteristics relate to homicide clearance. We integrate homicide records with American Community Survey (ACS) data and compare logistic regression, random forest, and histogram-based gradient boosting classifiers.

The project evaluates predictive performance, potential target leakage from victim-perpetrator relationship information, the contribution of Census features, temporal and geographic generalizability, and demographic disparities in classification errors. Historical trends cover 1980–2014, while the modeling dataset covers 2010–2014.

## 2. Requirements

The notebooks are designed for [Google Colab](https://colab.research.google.com/) and use Google Drive for persistent storage. You will need:

- A Google account and access to Google Drive.
- An internet connection to download data and retrieve Census estimates.
- **A valid U.S. Census Bureau API key.** This is required to run Notebook 01 from scratch.
- Python 3 and the following packages: NumPy, pandas, requests, PyArrow, scikit-learn, Matplotlib, Seaborn, and SHAP. GeoPandas is used for the state map in Notebook 05.

Most packages are available in Colab. If a dependency is missing, run the following in a notebook cell before running the setup cells:

```python
%pip install numpy pandas requests pyarrow "scikit-learn>=1.2" matplotlib seaborn shap geopandas
```

The scikit-learn version must support `OneHotEncoder(sparse_output=False)` and histogram gradient boosting class weights. Notebook 04 also includes a SHAP installation fallback. A CPU runtime is sufficient. Restart the runtime after installation if Colab requests it.

## 3. Data sources

| Dataset | Description | Source |
| --- | --- | --- |
| Homicide Reports, 1980–2014 | Historical homicide records compiled by the Murder Accountability Project (MAP) from FBI reporting data | [Kaggle dataset](https://www.kaggle.com/datasets/murderaccountability/homicide-reports) |
| ACS 2010–2014 five-year estimates | County and place-level socioeconomic and demographic characteristics | [Census API](https://api.census.gov/data/2014/acs/acs5) |
| State boundaries | Cartographic boundaries used for the state map in Notebook 05 | [Census boundary ZIP](https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_state_20m.zip) |

Download the homicide dataset from Kaggle and extract its CSV file. The Census tables are retrieved automatically by Notebook 01. The state boundary file is downloaded by Notebook 05 for the map.

## 4. Setup instructions

### Step 1: Prepare Google Drive

Create a folder named `cs439_project_data` in the root of My Drive. Inside it, create a folder named `raw` and upload the extracted homicide CSV. The CSV must contain the `Crime Solved` column. Notebook 01 automatically detects the file, so its exact filename does not matter. Keep only one CSV with this column in `raw/`.

The following structure is expected after running the notebooks:

```text
MyDrive/
└── cs439_project_data/
    ├── raw/
    │   └── <homicide dataset>.csv
    ├── processed/
    │   ├── homicides_census_merged.parquet
    │   ├── clearance_by_year_all_years.csv
    │   ├── census_place_acs2014.csv
    │   ├── census_county_acs2014.csv
    │   ├── cleaning_audit.csv
    │   ├── unmatched_cities.csv
    │   ├── baseline_results.csv
    │   └── ... (additional results)
    └── figures/
        └── ... (generated PNG figures)
```

The notebooks create `processed/` and `figures/` as needed. The original CSV is not modified.

### Step 2: Obtain and configure the Census API key

1. Request a free key at https://api.census.gov/data/key_signup.html.
2. Follow the instructions in the Census Bureau email to activate the key.
3. Open `01_clean_and_merge.ipynb` in Google Colab.
4. Select the **Secrets** tab (key icon) in the left sidebar.
5. Add a new secret named exactly `CENSUS_API_KEY` and paste the key into its value field.
6. Enable notebook access for that secret.

Notebook 01 retrieves the key with:

```python
from google.colab import userdata
CENSUS_KEY = userdata.get('CENSUS_API_KEY')
```

Do not paste the key into notebook source code, commit it to GitHub, or include it in screenshots. Each person reproducing the full data collection pipeline should configure their own key.

### Step 3: Open the notebooks

Download or clone the repository and open each `.ipynb` file in Colab using **File > Upload notebook**, or open the files directly from GitHub through Colab's notebook picker.

Run the Google Drive mounting cell and authorize access when prompted. All five notebooks use this default path:

```python
DATA_DIR = '/content/drive/MyDrive/cs439_project_data'
```

If your data is stored elsewhere, update `DATA_DIR` consistently in all five notebooks. The notebook files themselves do not have to be stored in the data directory.

## 5. Execution order

Run each notebook from top to bottom using **Runtime > Run all**. Wait for each notebook to finish before starting the next one. Intermediate files are saved to Google Drive, so the notebooks do not need to share the same runtime session.

| Order | Notebook | Purpose |
| --- | --- | --- |
| 1 | `01_clean_and_merge.ipynb` | Loads and cleans homicide records, computes historical clearance trends, retrieves ACS estimates, matches geographic records, and exports the merged dataset. |
| 2 | `02_eda_baselines.ipynb` | Conducts exploratory data analysis and trains majority-class and state-only logistic regression baselines. |
| 3 | `03_models.ipynb` | Compares classification models, evaluates relationship leakage and Census ablation, performs validation, and examines minority-class performance and permutation importance. |
| 4 | `04_interpret_fairness.ipynb` | Examines logistic regression coefficients and SHAP importance. Evaluates fairness by victim race and sex with and without selected demographic predictors. |
| 5 | `05_validation_tuning_thresholds.ipynb` | Performs extended validation, hyperparameter tuning, precision-recall analysis, threshold optimization, bootstrap confidence intervals, class weighting, and state mapping. |

### Running from preprocessed data

If the processed files are provided with the submission, place `homicides_census_merged.parquet` and `clearance_by_year_all_years.csv` in `processed/` and start with Notebook 02. This bypasses the Census API calls and raw data cleaning. If `baseline_results.csv` is also available, Notebook 03 can run without rerunning Notebook 02, although the EDA figures will not be regenerated.

For full end-to-end reproduction, run all five notebooks beginning with Notebook 01 and a valid Census API key.

### Runtime settings

Notebook 05 includes a `QUICK_MODE` setting:

```python
QUICK_MODE = False
```

Keep this set to `False` to reproduce the full experiments reported in the project. The notebook estimates approximately 20–30 minutes for its full run in Colab, although actual time depends on the runtime resources. Setting it to `True` reduces the search size, random forest tree count, and bootstrap repetitions for a trial run. Quick-mode results should not be used as the final reported results.

Notebook 03 also performs repeated model fitting and may take substantial time. Notebook 04 includes a SHAP analysis that can take several minutes.

## 6. Outputs and reproducibility

All result tables are written to `processed/`, and figures are saved as PNG files in `figures/`.

### Main generated files

| Notebook | Selected outputs |
| --- | --- |
| 01 | `homicides_census_merged.parquet`, `clearance_by_year_all_years.csv`, `cleaning_audit.csv`, `unmatched_cities.csv`, `census_place_acs2014.csv`, `census_county_acs2014.csv` |
| 02 | `baseline_results.csv` |
| 03 | `model_comparison_results.csv`, `relationship_leakage_summary.csv`, `census_ablation_results.csv`, `unsolved_case_performance.csv`, `feature_importance_A.csv`, `geographic_fold_results.csv`, `subgroup_fairness_results.csv` |
| 04 | `logistic_coefficients.csv`, `shap_importance.csv`, `fairness_race_conditions.csv`, `fairness_sex_conditions.csv`, `fairness_gap_summary.csv` |
| 05 | `model_comparison_three_schemes.csv`, `tuning_results.csv`, `threshold_sensitivity.csv`, `bootstrap_confidence_intervals.csv`, `class_weight_results.csv` |

### Figures used in the final report

| Figure content | Generated filename | Notebook |
| --- | --- | --- |
| Historical clearance trends | `fig2_clearance_trend_1980_2014.png` | 02 |
| Clearance by weapon and victim demographics | `fig3_clearance_demographics_weapon.png` | 02 |
| Model comparison and relationship leakage | `model_comparison_auc.png` | 03 |
| Threshold sensitivity | `fig6c_threshold_sensitivity.png` | 05 |
| Permutation feature importance | `feature_importance_A.png` | 03 |
| SHAP feature importance | `fig5b_shap_importance.png` | 04 |
| Fairness by victim race | `fig6a_fairness_by_race.png` | 04 |
| Fairness by victim sex | `fig6b_fairness_by_sex.png` | 04 |

Additional figures are generated by the notebooks, including the state clearance chart (`fig1_clearance_by_state.png`), ROC curves, confusion matrices, precision-recall curves, and a geographic state map (`fig1_map_clearance_by_state.png`). Notebook filenames retain their original figure numbering, which may differ from the numbering in the final report.

### Expected results

The full modeling dataset contains 72,170 homicide records and 31 columns from 2010–2014, including 50,298 solved cases (69.69%) and 21,872 unsolved cases (30.31%). The temporal split uses 44,011 training records from 2010–2012 and 28,159 test records from 2013–2014.

Representative results from the project include:

- Gradient boosting without relationship information: stratified cross-validation ROC-AUC of approximately 0.796 and temporal ROC-AUC of approximately 0.766.
- Gradient boosting with relationship information: stratified ROC-AUC of approximately 0.935, indicating potential target leakage.
- Tuned gradient boosting: temporal ROC-AUC of approximately 0.767.
- Optimized classification threshold of approximately 0.69: unsolved-case recall increases from 45.2% to 67.3%, and balanced accuracy increases from 0.667 to 0.699. Overall accuracy decreases from 0.749 to 0.709.

The notebooks use a random seed of 42. Small numerical differences may occur across library versions, runtime environments, or changes to source data. The original notebooks do not include a fully pinned dependency environment.

## 7. Troubleshooting

| Issue | Solution |
| --- | --- |
| Census secret missing or inaccessible | Confirm the exact name `CENSUS_API_KEY` and enable notebook access in Colab Secrets. |
| Census API request fails | Confirm the key is activated, check internet connectivity, and retry the request. Do not print or share the key when debugging. |
| Raw CSV not found | Confirm the file is extracted into `raw/`, the Drive is mounted, and `DATA_DIR` is correct. |
| Multiple matching homicide CSVs | Keep exactly one CSV containing the `Crime Solved` column in `raw/`. |
| Missing Parquet or baseline file | Run the preceding notebook or copy the supplied processed files into the expected folder. |
| Missing package or unsupported estimator argument | Install the required dependencies in Colab and restart the runtime if necessary. |
| Slow execution or memory limits | Close unused sessions, restart the runtime, or use `QUICK_MODE=True` in Notebook 05 for a preliminary run. |
| State map unavailable | Check GeoPandas and connectivity to the Census boundary download URL. |

## 8. Limitations and intended use

This project is intended for academic, retrospective analysis. The models identify statistical associations and do not establish causality. Historical reporting practices, geographic matching, missing investigative variables, and demographic disparities limit the interpretation and generalizability of the results. The models should not be used to prioritize individual investigations, allocate investigative resources, or predict criminal behavior.

## 9. References and resources

- [Murder Accountability Project](https://www.murderdata.org/)
- [Homicide Reports dataset on Kaggle](https://www.kaggle.com/datasets/murderaccountability/homicide-reports)
- [U.S. Census Bureau ACS API](https://api.census.gov/data/2014/acs/acs5)
- [Census API key registration](https://api.census.gov/data/key_signup.html)
- [pandas documentation](https://pandas.pydata.org/docs/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [SHAP documentation](https://shap.readthedocs.io/)
- [Google Colab](https://colab.research.google.com/)

See `Which Homicides Get Solved - Final Project Report.pdf` for the complete methodology, experimental results, limitations, and individual team member contributions.
