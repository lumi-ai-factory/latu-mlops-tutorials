# LUMI AI Factory: Introduction to MLOps Environment

## What is this course about

### Learn to use MLOps components by creating end to end workflow via Kubeflow Notebook and Pipeline. 

**Concrete steps to go through in example case:** Fetch and preprosess ERA5 climate data → move date into LUMI‑O object storage → Train Autoencoder to detect heatwave events in dataset and create labelled data from it..

This notebook goes through introduction and initialization of the environment, so please study this through carefully before diving into the example directories!

- The end‑to‑end workflow:  
  **ERA5 collection → preprocessing → push to LUMI‑O via FirecREST → run heatwave detection on Slurm → write `.csv` results.**
- What tokens and credentials you need to create.
- How to generate a `.env` file with environment variables and a `slurm_script.sh` for your FirecREST‑based LUMI job.

Course is divided into three sections under own directories. 
`100_Notebook_ERA5_example`goes through the above mentioned workflow using Jupyter notebook. Second section `200_Advanced_ERA5_example`introduces more advanced features like custom trainer to run training in LUMI using Kubeflow Trainer runtime. It includes various inference options and guides you through how to move workflow from individual notebooks into Kubeflow pipeline.
Third section is a bit of sidestep from Kubeflow and is about using our own Aitta inference service for various use-cases.

```
> ls kubeflow-instructions-notebooks
.
├── 100_Notebook_ERA5_example
│   ├── 101_ERA5_Fetch_and_clean_data.ipynb
│   ├── 102_ERA5_LUMI-O_operations.ipynb
│   ├── 103_ERA5_Training_in_LUMI_via_FirecREST.ipynb
│   ├── detect-heatwaves-training.py
│   └── slurm_script.sh
├── 200_Advanced_ERA5_example
│   ├── 201_ERA5-Training-in-LUMI-via-Kubeflow-trainer.ipynb
│   └── 202_ERA5-MLflow-one-time-inference.ipynb
├── 300_Aitta-examples
│   ├── 201_Aitta-Chat-completion.ipynb
│   └── 202_Aitta-LangGraph-example.ipynb
├── 00-Initizing-notebook-environment.ipynb
├── LICENCE
├── README.md
````
## What you need to create (tokens / access)

Before moving on with this guide you must create or obtain:

- **ECMWF**  
  - ERA5 API key + client ID/secret - Check cell below

- **LUMI**  
  - User account on LUMI
  - Computing project where to run training
  
- **LUMI‑O object store**  
  - [Access tokens for LUMI-O](https://docs.lumi-supercomputer.eu/storage/lumio/auth-lumidata-eu/) 

- **FirecREST**  
  - Token
  - Paths and LUMI project

- **MLflow**  
  - MLflow tracking server running in LUMI-K, or some accessible service
    - [MLflow installation to LUMI-K](https://docs.lumi-supercomputer.eu/runjobs/lumi-k/tutorials/mlflow/)
  - LUMI-O (or other S3 compatible artifact store) configured
  - Tracking URL, (credentials) and artifact store keys
     
- **Training and Slurm scripts**  
  - For training: The heatwave detection script `heatwave_detection.py` is included in this repository
  - For Slurm: `slurm_script.sh` will be created in the `00-Initizing_notebook_environment.ipynb` notebook

We will store these in a `.env` file and by calling that from notebooks we don't need to set up credentials in every notebook. Follow closely instructions in the `00-Initizing_notebook_environment.ipynb` notebook to set up your environment.

For Advanced examples we need to move from these env vars to LUMI-K and set up keys in Secret objects. That is instructed in detail in the `200_Advanced_ERA5_example` directory.

### Create account to ECMWF

Create account to [ECMWF](https://www.ecmwf.int/) site.
Login and verify email, go to Your Profile and accept all the following licences

![Image](CDS_API_licences_to_approve.png "Image")
 
Copy the CDS API access key from Your Profile -> API Key section to `CDSAPI_KEY` variable in the `00-Initizing_notebook_environment.ipynb` notebook.

More instruction about managing with CDS API [can be found from here](https://confluence.ecmwf.int/display/CKB/How+to+download+ERA5#HowtodownloadERA5-4-DownloadERA5familydatathroughtheCDSAPI), but it's not needed for this example.

## Ready?
If you have all the mentioned tokens and systems configured, you can move on to [Initialize the notebook environment](./00-Initizing_notebook_environment.ipynb)