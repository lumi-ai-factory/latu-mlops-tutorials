# Setting up environment for Advanced ERA5 examples
To run Advanced ERA5 examples you mush get access to LUMI-K and set up some secrets. These are needed for our custom Remote Trainer runtime and running Kubeflow Pipelines (KFP).

### Create account to ECMWF

If you want to collect other datasets or different time frame than provided with these instructs, you can create account to [ECMWF](https://www.ecmwf.int/) site and follow instructions from notebook `204_ERA5_Fetch_and_clean_2025_ERA5_data.ipynb`
Login and verify email, go to Your Profile and accept all the following licences

![Image](CDS_API_licences_to_approve.png "Image")
 
Copy the CDS API access key from Your Profile -> API Key section to `CDSAPI_KEY` variable in the `00-Initizing_notebook_environment.ipynb` notebook.

More instruction about managing with CDS API [can be found from here](https://confluence.ecmwf.int/display/CKB/How+to+download+ERA5#HowtodownloadERA5-4-DownloadERA5familydatathroughtheCDSAPI), but it's not needed for this example.
