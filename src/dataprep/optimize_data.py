import litdata as ld
import torch
import random
import polars as pl
import os
import argparse
from pydantic import BaseModel
from PIL import Image

class OptimizationArgsModel(BaseModel):
    training_csv: str
    output_dir: str
    train_ratio: float
    stratify: bool = False
    shuffle: bool = True
    include_unskilled: bool = False
    unskilled_ratio: float = 0.5



def get_args() -> OptimizationArgsModel:
    parser = argparse.ArgumentParser()

    # hyperparameters sent by the client are passed as command-line arguments to the script.
    parser.add_argument("--training-csv", type=str, default="data/raw/archive/sign_data/signature_pairs.csv")

    # Data, model, and output directories
    parser.add_argument("--output-dir", type=str, default="data/processed/ARCHIVE_data")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Proporción del split para entrenamiento")

    parser.add_argument("-s","--stratify", action="store_true", help="Habilita el estratificado")
    parser.add_argument("-z","--shuffle", action="store_true", help="Aleatoriza la muestra")
    parser.add_argument("-iu","--include_unskilled", action="store_true", help="Incluye ejemplos de pares genuina-genuina (otro autor)")
    parser.add_argument("-ur","--unskilled_ratio", type=float, default=0.5, help="Ratio de ejemplos unskilled en la clase 1")

    args, _ = parser.parse_known_args()

    optimization_args_model = OptimizationArgsModel(**args.__dict__)

    return optimization_args_model


def load_dataset_images(row):
    cloud_index, record = row
    path1 = record["img1"]
    path2 = record["img2"]
    label = record["label"]

    img1 = Image.open(path1).convert("L")
    img2 = Image.open(path2).convert("L")


    data = {"index": cloud_index, "image1": img1, "image2": img2, "class": torch.tensor(float(label), dtype=torch.float32)}
    return data

def stratify_df(df: pl.DataFrame, output_dir:str, include_unskilled: bool = False, unskilled_ratio: float = 0.5) -> pl.DataFrame:
    # Contar cuántos ejemplos hay por clase
    counts = df.group_by("label").len()
    min_count = counts["len"].min()

    balanced = []

    for label in df["label"].unique():
        # Omitir clase 2 si no se va a incluir
        if label == 2 and not include_unskilled:
            continue

        # Filtrar clase actual
        class_df = df.filter(pl.col("label") == label)

        # Ajustar tamaño según label
        if label == 0:
            sample_size = min_count
        elif label == 1:
            sample_size = int(min_count * (1 - unskilled_ratio))
        elif label ==2:
            sample_size = int(min_count * unskilled_ratio)
        else:
            continue  

        class_df = class_df.sample(n=sample_size, shuffle=True)

        # Si es clase 2 y se incluye, convertir a clase 1
        if label == 2:
            class_df = class_df.with_columns(
                pl.lit(1).cast(pl.Int64).alias("label")
            )

        balanced.append(class_df)

    # Concatenar y mezclar todo
    full: pl.DataFrame = pl.concat(balanced)
    print("Final label distribution after stratifying:")
    print(full.group_by("label").len())

    full = full.sample(n=len(full), shuffle=True)

    return full  # mezcla todo


if __name__ == "__main__":

    args = get_args()

    if not os.path.exists(args.training_csv):
        raise Exception(f"The csv file {args.training_csv} proportioned does not exists.")
    
    if not os.path.exists(args.output_dir):
        print(f"Output directory {args.output_dir} was not founded, creating it...")
        os.makedirs(args.output_dir)
    
    if args.unskilled_ratio >= 1:
        raise Exception("Unskilled ratio must be smaller than 1.")

    df = pl.read_csv(args.training_csv)
    print(f"Total data size: {len(df)}")

    if args.include_unskilled and not args.stratify:
        df = df.with_columns(
            pl.when(pl.col("label") == 2)
            .then(1)
            .otherwise(pl.col("label"))
            .alias("label")
        )

    # ─── Paso 1: separación de autores ───
    unique_authors = df["author"].unique().to_list()
    # print(unique_authors)
    random.shuffle(unique_authors)

    num_train_authors = int(len(unique_authors) * args.train_ratio)
    # print(f"Number of authors: {num_train_authors}")
    train_authors = set(unique_authors[:num_train_authors])
    val_authors = set(unique_authors[num_train_authors:])
    # print(f"Train Authors: {train_authors}")

    train_df = df.filter(pl.col("author").is_in(train_authors))
    val_df = df.filter(pl.col("author").is_in(val_authors))

    if args.stratify:
        train_df = stratify_df(train_df, args.include_unskilled, args.unskilled_ratio)
        if len(val_df) > 0:
            val_df = stratify_df(val_df, args.include_unskilled, args.unskilled_ratio)

    print(f"Train set size: {len(train_df)}")
    train_df.write_csv(os.path.join(args.output_dir, "train_signature_pairs.csv"))
    print(f"Validation set size: {len(val_df)}")
    val_df.write_csv(os.path.join(args.output_dir, "validation_signature_pairs.csv"))

    # ─── Paso 3: Prepara inputs para ld.optimize ───
    train_records = list(enumerate(train_df.to_dicts()))
    val_records = list(enumerate(val_df.to_dicts()))

    print(f"Optimizing train dataset with {len(train_records)} examples...")
    ld.optimize(
        fn=load_dataset_images,
        inputs=train_records,
        output_dir=os.path.join(args.output_dir, "train"),
        num_workers=4,
        chunk_bytes="64MB"
    )

    if len(val_records)>0:
        print(f"Optimizing validation dataset with {len(val_records)} examples...")
        ld.optimize(
            fn=load_dataset_images,
            inputs=val_records,
            output_dir=os.path.join(args.output_dir, "val"),
            num_workers=4,
            chunk_bytes="64MB"
        )

    print("✅ Optimization and split successfully done!")


