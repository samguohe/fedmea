import wandb
api = wandb.Api()

# run is specified by <entity>/<project>/<run_id>
run = api.run("joeyfe/(Fedmea_forui)fmnist-dircnn/test")

# save the metrics for the run to a csv file
metrics_dataframe = run.history()
metrics_dataframe.to_csv("metrics.csv")