import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from src.utils.data_utils import ImageStreamingDataset
from src.utils.transforms_utils import Invert, Standarize
from src.models import get_model
from litdata import StreamingDataLoader
import torchvision.transforms.v2 as T
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping, DeviceStatsMonitor
from lightning.pytorch.loggers import MLFlowLogger
import lightning as L
import torch
import argparse
import boto3
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

class Arguments(BaseModel):
    model_name: str = "signet-cd"
    lr: float = 1e-4
    weight_decay: float = 5e-4
    momentum: float = 0.9
    epochs: int = 10
    patience: int = 10
    batch_size: int = 128
    accelerator: str = "cpu"
    devices: int = 1
    subsample_train: float = 1.0
    subsample_test: float = 1.0
    model_dir: str = ""
    train: str = ""
    test: str = ""
    train_file: str = "train"
    test_file: str = "val"
    mlflow_arn: str = ""
    experiment_name: str = ""
    to_s3: bool = False
    verbose: bool = True

def get_argument_values():
    parser = argparse.ArgumentParser()

    # hyperparameters sent by the client are passed as command-line arguments to the script.
    parser.add_argument("--train-config", type=str)
    parser.add_argument("-s3", "--to_s3", action="store_true", help="Enable s3 uploading.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose mode.")
    args, _ = parser.parse_known_args()

    if args.train_config:
        import json
        with open(args.train_config, "r") as f:
            config_args: dict = json.load(f)

        config_args.update({
            'to_s3': args.to_s3,
            'verbose': args.verbose
        })

        return Arguments(**config_args)
    else:
        raise FileNotFoundError("No configuration file provided. Please provide a valid config file.")
    
def handle_checkpoint_and_resume_path(model_dir: str):
    ckpt_dir = os.path.join(model_dir, "checkpoints")
    ckpt_path = os.path.join(ckpt_dir, "best_model.ckpt")

    if not os.path.exists(ckpt_dir):
        print("Checkpoint directory does not exist. Creating it...")
        os.makedirs(ckpt_dir)

    if os.path.exists(ckpt_path):
        user_input = input(f"Checkpoint found at {ckpt_path}. Do you want to resume from it? [y/N]: ")
        if user_input.lower() == "y":
            print(f"Resuming training from checkpoint: {ckpt_path}")
        else:
            print("Training from scratch.")
            os.remove(ckpt_path)
            ckpt_path = None
    else:
        print("No checkpoint found. Training from scratch.")
        ckpt_path = None
    
    return ckpt_path



def main():
    
    args = get_argument_values()

    model = get_model(
        name=args.model_name,
        lr=args.lr,
        weight_decay=args.weight_decay, 
        momentum=args.momentum,
    )

    ckpt_path = handle_checkpoint_and_resume_path(args.model_dir,)

    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss", 
        filename="best_model",
        dirpath=os.path.join(args.model_dir, "checkpoints"),
        save_top_k=1,
    )
    early_stop_callback = EarlyStopping(
        monitor="val_loss", 
        patience=args.patience, 
        verbose=True,
        mode="min"
    )
    device_stats_callback = DeviceStatsMonitor()


    if args.mlflow_arn:
        logger=MLFlowLogger(
            experiment_name="signature-verification-train-" + args.experiment_name,
            tracking_uri=args.mlflow_arn,
        )
        logger.log_hyperparams({
            "learning_rate":args.lr,
            "weight_decay":args.weight_decay,
            "momentum":args.momentum,
            "batch_size":args.batch_size,
        })

        trainer = L.Trainer( 
            max_epochs=args.epochs,
            min_epochs=5,
            callbacks=[
                early_stop_callback,
                checkpoint_callback,
                device_stats_callback
            ],
            default_root_dir=args.model_dir,
            accelerator=args.accelerator,
            devices=args.devices,
            logger=logger,
            strategy="fsdp" if args.devices > 1 else "auto",
            log_every_n_steps=50,
        )
    else:
        trainer = L.Trainer( 
            max_epochs=args.epochs,
            min_epochs=15,
            callbacks=[
                early_stop_callback,
                checkpoint_callback,
                device_stats_callback
            ],
            default_root_dir=args.model_dir,
            accelerator=args.accelerator,
            devices=args.devices,
            strategy="fsdp" if args.devices > 1 else None,
        )

    transform = T.Compose([
        T.Grayscale(1),
        T.Resize((155, 220), interpolation=3), # bilinear
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        Invert(), 
    ])

    train_dataset = ImageStreamingDataset(
        input_dir=os.path.join(args.train, args.train_file), 
        transform=transform,
        subsample = args.subsample_train
    )

    val_dataset = ImageStreamingDataset(
        input_dir=os.path.join(args.train, args.test_file), 
        transform=transform,
        subsample = args.subsample_test
    )

    train_loader = StreamingDataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=4,
        shuffle=True
    )

    val_loader = StreamingDataLoader(
        val_dataset,
        batch_size=args.batch_size,
        num_workers=4,
        shuffle=True
    )

    if args.verbose:
        print(f"Initializing the model with hyperparameters:\n- Learning rate:{args.lr}\n- Weight Decay:{args.weight_decay}\n- Momentum:{args.momentum}")
        print(f"Starting the training loop with\n- Batch Size:{args.batch_size}\n- Epochs: {args.epochs}")
        print(f"Train path: {os.path.join(args.train, args.train_file)}")
        print(f"Validation path: {os.path.join(args.train, args.test_file)}")
        print(f"Train dataset size: {len(train_dataset)}")
        print(f"Validation dataset size: {len(val_dataset)}")


    trainer.fit(
        model, 
        train_dataloaders=train_loader, 
        val_dataloaders=val_loader, 
        ckpt_path=ckpt_path if ckpt_path else None, 
    )
    if args.verbose:
        print("Training task ended sucesfully!...")
        print(f"Best model path:{checkpoint_callback.best_model_path}")
        print(f"Best model score:{checkpoint_callback.best_model_score}")

    if args.to_s3:
        s3_client = boto3.client("s3")
        
        try:
            s3_client.upload_file(checkpoint_callback.best_model_path, args.model_dir, "model/" + args.experiment_name + ".ckpt")
            print(f"Model uploaded sucesfully to s3://{args.model_dir}/model/{args.experiment_name}.ckpt")
        except Exception as e:
            print(f"Error while uploading model: {e}")

if __name__ == "__main__":
    main()

