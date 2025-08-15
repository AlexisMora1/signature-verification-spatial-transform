import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from src.utils.data_utils import ImageStreamingDataset
from src.utils.transforms_utils import Invert, Standarize
from models.signet_module import SigNetCD
from litdata import StreamingDataLoader
import torchvision.transforms.v2 as T
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from lightning.pytorch.loggers import MLFlowLogger
import lightning as L
import torch
import argparse
import boto3
from dotenv import load_dotenv

load_dotenv()

def get_argument_values():
    parser = argparse.ArgumentParser()

    # hyperparameters sent by the client are passed as command-line arguments to the script.
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--momentum", type=float, default=0.9)

    # training settings
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--accelerator", type=str, default="cpu")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--subsample-train", type=float, default=1.0)
    parser.add_argument("--subsample-test", type=float, default=1.0)

    # Data, model, and output directories
    parser.add_argument("--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR"))
    parser.add_argument("--train", type=str, default=os.environ.get("SM_TRAIN_PATH"))
    parser.add_argument("--test", type=str, default=os.environ.get("SM_TEST_PATH"))
    parser.add_argument("--train-file", type=str, default="train")
    parser.add_argument("--test-file", type=str, default="val")
    parser.add_argument("--mlflow-arn", type=str, default=os.environ.get("SM_MLFLOW_ARN"))
    parser.add_argument("--experiment_name", type=str, default="")

    args, _ = parser.parse_known_args()

    return args

def main():
    print("Getting the arguments for training...")
    args = get_argument_values()
    print(f"Environment: {os.environ.get('SM_CHANNEL_TRAIN')}")

    print(f"Initializing the model with hyperparameters:\n- Learning rate:{args.lr}\n- Weight Decay:{args.weight_decay}\n- Momentum:{args.momentum}")
    model = SigNetCD(
        lr=args.lr,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
    )

    print("Defining callbacks...")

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

    print("Setting up the Trainer module...")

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
                checkpoint_callback
            ],
            default_root_dir=args.model_dir,
            accelerator=args.accelerator,
            devices=args.devices,
            logger=logger,
            strategy="fsdp" if args.devices > 1 else "auto",
            log_every_n_steps=10
        )
    else:
        trainer = L.Trainer( 
            max_epochs=args.epochs,
            min_epochs=15,
            callbacks=[
                early_stop_callback,
                checkpoint_callback
            ],
            default_root_dir=args.model_dir,
            accelerator=args.accelerator,
            devices=args.devices,
            strategy="fsdp" if args.devices > 1 else None,
        )

    print("Enabling LitData optimized loading...")

    transform = T.Compose([
        T.Grayscale(1),
        T.Resize((155, 220), interpolation=3), # bilinear
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        Invert(),
        Standarize(0.1479)  
    ])

    print(f"Train path: {os.path.join(args.train, args.train_file)}")
    print(f"Validation path: {os.path.join(args.train, args.test_file)}")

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

    try:
        print(f"Train dataset size: {len(train_dataset)}")
        print(f"Validation dataset size: {len(val_dataset)}")
    except Exception as e:
        print(f"Error getting dataset sizes: {e}")
        print("Procceding without checking dataset sizes...")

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

    print(f"Starting the training lopp with\n- Batch Size:{args.batch_size}\n- Epochs: {args.epochs}")
    trainer.fit(
        model, 
        train_dataloaders=train_loader, 
        val_dataloaders=val_loader, 
    )
    print("Training job ended sucesfully!...")
    print(f"Best model path:{checkpoint_callback.best_model_path}")
    print(f"Best model score:{checkpoint_callback.best_model_score}")

    s3_client = boto3.client("s3")
    
    try:
        s3_client.upload_file(checkpoint_callback.best_model_path, args.model_dir, "model/" + args.experiment_name + ".ckpt")
        print(f"Model uploaded sucesfully to s3://{args.model_dir}/model/{args.experiment_name}.ckpt")
    except Exception as e:
        print(f"Error while uploading model: {e}")

if __name__ == "__main__":
    main()

