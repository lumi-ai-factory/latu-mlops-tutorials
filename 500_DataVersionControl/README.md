# Data version controlling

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
In LAIFS MLOps environment we have two supported options: MLflow Dataset Tracking and DVC. If you prefer using something else, by all means do so. 


### MLflow Dataset Tracking
[MLflow Dataset Tracking](https://mlflow.org/docs/latest/ml/dataset/) is new feature in open source ML lifecycle tool MLflow. It is easy to adopt when you already track your ML training runs in MLflow. 
Example in `501_DataVersionControl-with-MLflow.ipynb` notebook

### DVC
[DVC by lakeFS](https://dvc.org/) is open source data version controlling application. It uses Git repository to store metadata and S3 (LUMI-O in our case) for data artifacts. It't very convenient to use in situations where you do your code version controlling with Github or Gitlab.
Example in Pipeline.
Pipeline uses our base image from LUMI-K registry which has Python 3.11 and DVC 3.50.1 installed. 

## Which one to select?