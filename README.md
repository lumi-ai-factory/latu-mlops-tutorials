# LUMI AI Factory: Introduction to MLOps Environment

## What is this course about

### Learn to use MLOps components by creating end to end workflow via Kubeflow Notebook and Pipeline. 

**Concrete steps to go through in example case:** Fetch and preprosess ERA5 climate data → push data into LUMI‑O object storage → send training file to LUMI via FirecREST → use LUMI to Train Autoencoder to detect heatwave events in dataset while tracking metrics and model to MLflow and push labelled dataset from it to LUMI-O.
In the pipelines we go even further, we'll improve the detection by training XGBoost model from labelled dataset and use it to set up inference service for heatwave event detection.

This README and the initialization notebook `00_Initializing_notebook_environment.ipynb` goes through introduction and initialization of the environment, so please study these through carefully before diving into the example directories!

- What tokens and credentials you need to create.
- How to generate a `.env` file with environment variables and a `slurm_script.sh` for your FirecREST‑based LUMI job.

Course is divided into four sections under own directories. 
`100_Notebook_ERA5_example`goes through the above mentioned workflow using Jupyter notebook. Second section `200_Advanced_ERA5_example`introduces more advanced features like custom trainer to run training in LUMI using Kubeflow Trainer runtime. It includes various inference options and guides you through how to move workflow from individual notebooks into Kubeflow pipeline as well as collecting own ERA5 dataset from ECMWF.
Third step `300_KFPipelines` introduces the beaf of this course: Kubeflow Pipelines. It packages the steps done with notebooks into Pipeline which will run whole pipeline step by step and which can be scheduled for example daily runs. There are several pipeline examples there from the simple example to more advanced set up with scaled tasks and updating model in KServe inference service after training. 
Fourth section is a bit of sidestep from Kubeflow and is about using our own Aitta inference service for various use-cases.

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
│   ├── 202_ERA5-MLflow-one-time-inference.ipynb
│   ├── CDS_API_licences_to_approve.png
│   └── README.md
├── 300 KFPipelines
│   ├── 301_ERA5-example-pipeline.py
│   ├── 302_ERA5-advanced-example-pipeline.py
│   ├── RATIONALE.md
│   └── README.md
├── 400_Aitta-examples
│   ├── 401_Aitta-Chat-completion.ipynb
│   └── 402_Aitta-LangGraph-example.ipynb
├── 00_Initializing_notebook_environment.ipynb
├── LICENCE
├── README.md
````
## What you need to create (tokens / access)

Before moving on with this guide you must create or obtain:

- **LUMI**  
  - User account on LUMI
  - Computing project where to run training
  
- **LUMI‑O object store**  
  - [Access tokens for LUMI-O](https://docs.lumi-supercomputer.eu/storage/lumio/auth-lumidata-eu/) 

- **FirecREST**  
  - Token
  - Paths and LUMI project

- **MLflow**  
  - MLflow tracking server running in LUMI-K, or some other accessible service
    - [MLflow installation to LUMI-K](https://docs.lumi-supercomputer.eu/runjobs/lumi-k/tutorials/mlflow/)
      - **NOTE!** You must configure LUMI-O (or other S3 compatible artifact store) for artifact store, since the artifact store doesn't work in template with default settings.
      - **NOTE!** YOU must create bucket for MLflow (will be done in notebooks 102 and add your LUMI-O credentials to slurm script and .env in notebook 00.
      - With default settings MLflow comes with PostgreSQL database. That is good for testing but for the real use, consider configuring Pukki DBaaS (see note in Advanced notes section below)
  - LUMI-O (or other S3 compatible artifact store) configured
  - Tracking URL, (credentials) and artifact store keys
     
- **Training and Slurm scripts**  
  - For training: The training script `detect-heatwaves-training.py` is included in this repository
  - For Slurm: `slurm_script.sh` will be created in the `00-Initizing_notebook_environment.ipynb` notebook

We will store these in a `.env` file and by calling that from notebooks we don't need to set up credentials in every notebook. Follow closely instructions in the `00_Initializing_notebook_environment.ipynb` notebook to set up your environment.

For Advanced examples we need to move from these env vars to LUMI-K and set up keys in Secret objects. That is instructed in detail in the `200_Advanced_ERA5_example` directory.

## Ready?
If you have all the mentioned tokens and systems configured, you can move on to **Kubeflow Dashboard**. 
First open `Projects -> + New Project` and create project for your Kubeflow work. Select suitable project from `Group` dropdown.
Next open `Kubeflow Dashboard -> Notebooks -> + New Notebook` Give name to your notebook instance and select JupyterLab. For the resources I'd recommend 2cpu, 8gigs of RAM and 15gigs of storage. No need to touch anyting else.


When notebook server is created and ready, click `CONNECT` to open your JupyterLab. 
When in JupyterLab, Launch New terminal and clone this repository 

`git clone https://github.com/lumi-ai-factory/kubeflow-instructions-notebooks.git` 

Then proceed with [Initialize the notebook environment](./00_Initializing_notebook_environment.ipynb)

## Advanced notes
**MLflow + Pukki DBaaS** 

IF you install MLflow into LUMI-K with instructions from [MLflow tutorial](https://docs.lumi-supercomputer.eu/runjobs/lumi-k/tutorials/mlflow/) (and later if you use default MLflow with is installed with Kubeflow namespace) and want to build it as more production ready installation. You must consider using [Pukki DB](https://pukki.dbaas.csc.fi/) as a service instead of default postgress db. 
When installing and configuring Pukki with [instructions from CSC Docs](https://docs.csc.fi/support/tutorials/pukki_data_migration/) you must notice that LUMI-K is using random IP:s instead of dedicated egress ip for external communication. Therefore [you must request dedicated egress ip](https://docs.lumi-supercomputer.eu/runjobs/lumi-k/configuration/network/) for your namespace.