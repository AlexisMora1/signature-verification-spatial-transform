from src.utils.data_utils import ImageStreamingDataset
from src.utils.transforms_utils import Invert, Standarize
from src.models.signet_module import SigNet
from src.utils.utils import get_threshold_candidates, plot_confussion_matrix, plot_histogram_with_thresholds
from litdata import StreamingDataLoader
import torchvision.transforms.v2 as T
from torch import tensor
from torchmetrics.classification import (
    BinaryAccuracy, 
    BinaryPrecision,
    BinaryRecall,
    BinaryF1Score,
)
import torch
import mlflow
import argparse
import os
from dotenv import load_dotenv
import polars as pl
from rich.progress import Progress
from pathlib import Path

load_dotenv()

BEST_MODEL_PATH = r"model\signet_cedar_cd_v1.ckpt"

# def 

def get_argument_values():
    parser = argparse.ArgumentParser()

    # hyperparameters sent by the client are passed as command-line arguments to the script.
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--momentum", type=float, default=0.9)

    # Data, model, and output directories
    parser.add_argument("--model-dir", type=str, default=BEST_MODEL_PATH)
    parser.add_argument("--test", type=str, default=os.environ.get("SM_TRAIN_PATH"))
    parser.add_argument("--subsample", type=float, nargs="+", default=1.0)
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--test-file", type=str, nargs="+", default="val", required=True)
    parser.add_argument("--save-results", type=str, default="")
    parser.add_argument("--mlflow-arn", type=str, default=os.environ.get("SM_MLFLOW_ARN"))
    parser.add_argument("--experiment_name", type=str, default="")

    args, _ = parser.parse_known_args()

    return args

def main():
    print("Getting the arguments for training...")
    args = get_argument_values()

    if len(args.subsample) != len(args.test_file):
        raise ValueError("Subsample and Test file must be the same length...")

    print(f"Received {len(args.test_file)}")
    full_df = pl.DataFrame({
        "distance": [],
        "label": [],
        "dataset": [], 
        "2_sigma_threshold":[], 
        "1.5_sigma_threshold":[], 
        "3_sigma_threshold":[]
    })
    full_metrics_df = pl.DataFrame({
        "accuracy": [],
        "precision": [],
        "recall": [],
        "f1score": [],
        "threshold": [],
        "dataset":[]
    })
    # mlflow.set_tracking_uri(args.mlflow_arn)

    # mlflow.set_experiment(args.experiment_name)
    for idx, test_file in enumerate(args.test_file):
        dataset_name = test_file.split("_")[0]
        print(f"Evaluation dataset name: {dataset_name}")
        

        transform = T.Compose([
            T.Grayscale(1),
            T.Resize((155, 220), interpolation=3), # bilinear
            T.ToImage(),
            T.ToDtype(torch.float32, scale=True),
            Invert(),
            Standarize(0.1479)  
        ])

        print("Loading model...")
        model = SigNetCD.load_from_checkpoint(
            BEST_MODEL_PATH, 
            lr=args.lr,
            weight_decay=args.weight_decay,
            momentum=args.momentum,
        )
        model.eval()
        device = torch.device("cpu")
        model = model.to(device)
        print("Model loaded from checkpoint sucesfully!...")
        
        val_dataset = ImageStreamingDataset(
            input_dir=os.path.join(args.test, test_file), 
            transform=transform,
            subsample=args.subsample[idx]
        )

        print(f"Evaluating with {len(val_dataset)} examples from {dataset_name} dataset.")

        loader =  StreamingDataLoader(val_dataset, batch_size=args.batch_size, shuffle=True)

        all_preds = []
        all_labels = []


        with Progress() as progress:
            task = progress.add_task("[cyan] Evaluating dataset...", total=len(val_dataset))
            for img1, img2, label in loader:
                with torch.no_grad():
                    img1, img2 = img1.to(device), img2.to(device)
                    y_hat = model(img1, img2)
                    # print(f"Input {i+1} - Predicted: {y_hat.item()}, Actual: {label.item()}")
                    all_preds.append(y_hat)
                    all_labels.append(label)
                    progress.update(task, advance=len(img1))
        
        all_preds = torch.cat(all_preds)
        # print("Mínimo valor de predicción:", all_preds.min())
        all_labels = torch.cat(all_labels)

        print("Creating evaluation dataframe...")

        preds_np = all_preds.cpu().numpy()
        labels_np = all_labels.cpu().numpy()

        df = pl.DataFrame({
            "distance": preds_np,
            "label": labels_np,
            "dataset": [dataset_name] * len(labels_np)
        })
        
        print("Getting possible thresholds from data...")
        thresholds = get_threshold_candidates(df)

        df = df.with_columns(
            (pl.col("distance")>thresholds["2_sigma_threshold"]).cast(pl.Int8).alias("2_sigma_threshold"),
            (pl.col("distance")>thresholds["1.5_sigma_threshold"]).cast(pl.Int8).alias("1.5_sigma_threshold"),
            (pl.col("distance")>thresholds["3_sigma_threshold"]).cast(pl.Int8).alias("3_sigma_threshold"),
        )

        model_name = Path(BEST_MODEL_PATH).stem 

        plot_histogram_with_thresholds(df, thresholds, f"data/evaluations/{model_name}/histograms/histogram_{dataset_name}.png", dataset_name)

        predicts_thresholds = ["2_sigma_threshold", "1.5_sigma_threshold", "3_sigma_threshold"]

        metrics = []

        for threshold in predicts_thresholds:
            #here we shpuld calculate all the metrics
            preds = tensor(
                df.select(pl.col(threshold)).to_series().to_numpy()
            )

            targets = tensor(
                df.select(pl.col("label")).to_series().to_numpy()
            )

            plot_confussion_matrix(preds, targets, f"Confussion Matrix for {threshold}, dataset {dataset_name}", ["Genuine", "Foreign"], f"data/evaluations/{model_name}/confmat/confmat_{threshold}_{dataset_name}.png")

            accuracy = BinaryAccuracy()
            accuracy_metric= accuracy(preds, targets)

            precision = BinaryPrecision()
            precision_metric= precision(preds, targets)

            recall = BinaryRecall()
            recall_metric= recall(preds, targets)

            f1score = BinaryF1Score()
            f1score_metric= f1score(preds, targets)

            metrics.append({
                "accuracy": accuracy_metric.item(),
                "precision": precision_metric.item(),
                "recall": recall_metric.item(),
                "f1score": f1score_metric.item(),
                "threshold": threshold,
                "dataset": dataset_name
            })

        metrics_df = pl.DataFrame(metrics)

        full_metrics_df = pl.concat([full_metrics_df, metrics_df], how="vertical_relaxed")

            # plots.append({
            #     f"confussion_matrix_{threshold}": confmat_fig
            # })
        
        # with mlflow.start_run() as run:

        #     # mlflow.sklearn.log_model(sk_model=model, input_example=X_test, name="model")
        #     mlflow.log_figure(kde_plot_fig, f"{dataset_name}_model_density.png")

        #     for metric in metrics:
        #         mlflow.log_metrics(
        #             metric
        #         )

        #     # Log plots
        #     for plot in plots:
        #         key, value = list(plot.items())[0]
        #         mlflow.log_figure(value, f"{key}.png")

        full_df = pl.concat([full_df, df], how="vertical_relaxed")
    
    if args.save_results:
        full_df.write_csv(args.save_results)

        full_metrics_df.write_csv(f"data/evaluations/{model_name}/metrics.csv")

        print(f"Dataframe saved with name {args.save_results}")
    




if __name__ == "__main__":
    main()

