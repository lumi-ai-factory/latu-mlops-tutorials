# Data version controlling

> 🚧 **Work in progress:** this section doesn't match the current LATU setup yet. Skip it for now.

## Why Dataset Tracking Matters
Dataset tracking is essential for reproducible machine learning and provides several key benefits:

- Data Lineage: Track the complete journey from raw data sources to model inputs
- Reproducibility: Ensure experiments can be reproduced with identical datasets
- Version Control: Manage different versions of datasets as they evolve
- Collaboration: Share datasets and their metadata across teams
- Evaluation Integration: Seamlessly integrate with MLflow's evaluation capabilities
- Production Monitoring: Track datasets used in production inference and evaluation
* Source [MLflow Dataset Tracking](https://mlflow.org/docs/latest/ml/dataset/)

## LAIFS tools for Data version controlling
In LATU we have two supported options: MLflow Dataset Tracking and DVC. If you prefer using something else, by all means do so. 


### MLflow Dataset Tracking
[MLflow Dataset Tracking](https://mlflow.org/docs/latest/ml/dataset/) is new feature in open source ML lifecycle tool MLflow. It is easy to adopt when you already track your ML training runs in MLflow. 
Example in `501_DataVersionControl-with-MLflow.ipynb` notebook

### DVC
[DVC by lakeFS](https://dvc.org/) is open source data version controlling application. It uses Git repository to store metadata and S3 (LUMI-O in our case) for data artifacts. It't very convenient to use in situations where you do your code version controlling with Github or Gitlab.
Example in `502_ERA5-dataset-vc-example-pipeline.py` pipeline.
Pipeline uses our base image from LUMI-K registry which has Python 3.11 and DVC 3.50.1 installed. 

#### How DVC Git versioning is intended to work
The standard workflow is:
- One Git repository per project.This repo lives somewhere persistent: e.g. GitHub

**Step 1:**
Create Git repository for your project (Or fork this repo in this case into your your Github profile) and download it to your workstation.

**NOTE!** If you are running the pipeline 502, you don't need to do following steps, since those are done in the pipeline!

**Step 2**
Initialize DVC in that Git repo
In your project root (which is a Git repo):

```bash
git init  # or clone existing repo
dvc init
git add .dvc .gitignore
git commit -m "Initialize DVC"
```

This creates:
```
.dvc/ directory (DVC internals)

.dvc/config (remote configuration)

.gitignore updated to ignore actual data files.
```
**Step 3:**
Add data to DVC
Place your dataset in the repo, e.g. data/raw/data.csv, then:

bash
dvc add data/raw/data.csv
This creates:

data/raw/data.csv.dvc (a small pointer file with a hash)

Updates .gitignore to ignore data/raw/data.csv.

Commit the .dvc pointer to Git

bash
git add data/raw/data.csv.dvc .gitignore
git commit -m "Add raw dataset via DVC"
git push origin main
The actual data is not in Git; only the .dvc pointer is.

Configure and push data to S3 remote

bash
dvc remote add -d myremote s3://my-bucket/my-dvc-cache
dvc push
This uploads the actual data files to your S3 bucket, while the .dvc pointer and config go to Git.

Others (or CI) pull data via Git + DVC
Clone the repo:

bash
git clone <repo-url>
cd <repo>
dvc pull
DVC reads the .dvc file, then downloads the data from S3.

When data changes, update DVC
Modify the dataset:

bash
dvc add data/raw/data.csv
git add data/raw/data.csv.dvc
git commit -m "Update dataset"
git push
dvc push
Each commit of the .dvc file is a new version of the dataset.

## Which one to select?

WIP