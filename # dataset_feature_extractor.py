# dataset_feature_extractor.py

from datasets import load_dataset
import pandas as pd
from pathlib import Path

DATASETS = [
    "vargr/main_instagram",
    "Marcuso/instagram-images-with-captions-and-embeddings",
    "avihayamor/social-instagram-marketing",
    "scene-genie/captioned-instagram-dataset-big",
    "maayan890/instagram-engagement-eda"
]

OUTPUT_DIR = Path("dataset_reports")
OUTPUT_DIR.mkdir(exist_ok=True)

for dataset_name in DATASETS:

    print(f"\n{'='*80}")
    print(f"Loading: {dataset_name}")
    print(f"{'='*80}")

    try:
        ds = load_dataset(dataset_name)

        for split in ds.keys():

            print(f"\nSplit: {split}")

            dataset = ds[split]

            print(f"Rows: {len(dataset)}")

            columns = dataset.column_names

            print("\nColumns:")
            for col in columns:
                print(f" - {col}")

            # sample dataframe
            sample_size = min(1000, len(dataset))

            df = dataset.select(
                range(sample_size)
            ).to_pandas()

            # schema report
            schema_report = pd.DataFrame({
                "column": df.columns,
                "dtype": [str(df[c].dtype) for c in df.columns],
                "missing_values": [df[c].isna().sum() for c in df.columns],
                "missing_percent": [
                    round(df[c].isna().mean()*100, 2)
                    for c in df.columns
                ]
            })

            file_name = (
                dataset_name
                .replace("/", "_")
                + f"_{split}_schema.csv"
            )

            schema_report.to_csv(
                OUTPUT_DIR / file_name,
                index=False
            )

            print(
                f"Schema saved: {file_name}"
            )

            # save sample rows
            sample_file = (
                dataset_name
                .replace("/", "_")
                + f"_{split}_sample.csv"
            )

            df.head(100).to_csv(
                OUTPUT_DIR / sample_file,
                index=False
            )

            print(
                f"Sample saved: {sample_file}"
            )

    except Exception as e:

        print(
            f"Error loading {dataset_name}"
        )

        print(e)

print("\nFinished!")