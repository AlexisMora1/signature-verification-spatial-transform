
import argparse

parser = argparse.ArgumentParser()

# hyperparameters sent by the client are passed as command-line arguments to the script.
parser.add_argument("--training-csv", type=str, default="data/raw/archive/sign_data/signature_pairs.csv")
parser.add_argument("--training-dir", type=str, default="data/raw/archive/sign_data")

# Data, model, and output directories
parser.add_argument("--output-dir", type=str, default="data/processed/ARCHIVE_data")
parser.add_argument("--train_ratio", type=float, default=0.8, help="Proporción del split para entrenamiento")

args, _ = parser.parse_known_args()

training_csv = args.training_csv
training_dir = args.training_dir
output_dir = args.output_dir




from src.utils.data_utils import ImageDataset
import litdata as ld
import random
import argparse
import os



dataset = ImageDataset(
    training_csv=training_csv,
    training_dir=training_dir,
)

def load_dataset_images(index):
    cloud_index, local_index = index
    img1, img2, label = dataset.__getitem__(local_index)
    data = {"index": cloud_index, "image1": img1, "image2": img2, "class": label}
    return data

if __name__ == "__main__":

    # ---------- Estratificación y split ----------
    print(f"Total data size: {len(dataset)}")
    class_0 = [i for i in range(len(dataset)) if dataset[i][2] == 0]
    class_1 = [i for i in range(len(dataset)) if dataset[i][2] == 1]

    print(f"Total class 0 size: {len(class_0)}")
    print(f"Total class 1 size: {len(class_1)}")

    min_class_size = min(len(class_0), len(class_1))
    class_0 = class_0[:min_class_size]
    class_1 = class_1[:min_class_size]

    random.shuffle(class_0)
    random.shuffle(class_1)

    split_0 = int(args.train_ratio * len(class_0))
    split_1 = int(args.train_ratio * len(class_1))

    train_indices = class_0[:split_0] + class_1[:split_1]
    val_indices   = class_0[split_0:] + class_1[split_1:]

    random.shuffle(train_indices)
    random.shuffle(val_indices)
    print("Dataset shuffled and balanced... Starting optimization")

    # ---------- Optimización con LitData ----------

    print(f"Optimizing train dataset with {len(train_indices)} examples...")
    ld.optimize(
        fn=load_dataset_images,
        inputs=list(enumerate(train_indices[:2])),
        output_dir=os.path.join(args.output_dir, "train"),
        num_workers=4,
        chunk_bytes="64MB"
    )

    print(f"Optimizing validation dataset with {len(val_indices)} examples...")
    ld.optimize(
        fn=load_dataset_images,
        inputs=list(enumerate(val_indices[:2])),
        output_dir=os.path.join(args.output_dir, "val"),
        num_workers=4,
        chunk_bytes="64MB"
    )

    print("✅ Optimization and split sucesfully done!")
