# HEATWAVE APP
## Simple web app to test deployed model

I've build (or Claude has) a simple web app to try the model we built. The deployment pulls my public image from LUMI-K registry which uses your deployed model from KServe.
To deploy:

1. Create namespace for your app: For example `heatwave-app`
2. Modify `deployment.yaml` by adding your new namespace name into several places AND add your KServe `model-predictor...` url into it! (There are two URL's in KServe isvc deployment, so pay attention to take the predictor one)
3. Use terminal to deploy the yaml `oc apply -f deployment.yaml`
4. Go into LUMI-K web console to check if the app deployment goes succesfully and get the Route for it.
5. Follow Route to test it out. 
