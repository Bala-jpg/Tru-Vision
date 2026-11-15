import argparse
import sys
from pathlib import Path


def download_include_dataset(target_dir: Path | None = None) -> Path:
    """
    Downloads the AI4Bharat INCLUDE dataset (pre-extracted MediaPipe landmarks format)
    from Kaggle using the kaggle-api command line tool.
    """
    dataset_slug = "swaptr/isl-mediapipe-holistic-landmarks-generation"
    data_dir = Path(__file__).resolve().parent
    dataset_dir = target_dir or data_dir / "dataset" / "raw"

    print(f"Target dataset directory: {dataset_dir}")
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Check for kaggle package
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("Error: The 'kaggle' python package is not installed.")
        print("Please install it via: pip install kaggle")
        print("Also ensure your API token '~/.kaggle/kaggle.json' is configured.")
        sys.exit(1)

    print(f"Initiating download for Kaggle dataset: '{dataset_slug}'...")
    try:
        api = KaggleApi()
        api.authenticate()

        # Download and unzip directly
        api.dataset_download_files(dataset_slug, path=str(dataset_dir), unzip=True)
        print("INCLUDE dataset download and extraction complete!")
        return dataset_dir
    except Exception as e:
        print(f"Failed to download dataset: {e}")
        print("Please verify your Kaggle API credentials.")
        print(
            f"Alternatively, download it manually from: https://www.kaggle.com/datasets/{dataset_slug}"
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download INCLUDE hand-landmark data from Kaggle.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "dataset" / "raw",
        help="Directory for the downloaded and extracted dataset.",
    )
    args = parser.parse_args()
    try:
        download_include_dataset(args.output)
    except Exception:
        sys.exit(1)
