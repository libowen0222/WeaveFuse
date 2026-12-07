from .data import prepare_dataset

if __name__ == "__main__":
    for dataset in ("california_housing", "communities_crime", "adult"):
        prepare_dataset(dataset)