import ogbench
import os
from argparse import ArgumentParser


if __name__ == '__main__':

    parser = ArgumentParser()

    parser.add_argument("--ds_names", nargs='+', help="Dataset names for multiple downloads", required=True)

    args = parser.parse_args()
    dataset_names = args.ds_names




    ogbench.download_datasets(
        dataset_names,  # List of dataset names.
        dataset_dir=f'{os.environ["SCRATCH"]}/.ogbench/data',  # Directory to save datasets (optional).
    )
