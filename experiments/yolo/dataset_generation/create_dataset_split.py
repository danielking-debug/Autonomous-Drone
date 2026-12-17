import json
import shutil
from collections import defaultdict
from pathlib import Path


SOURCE = Path(
    "experiments/yolo/dataset_generation/staging_full"
)

OUTPUT = Path(
    "experiments/yolo/dataset_generation/dataset_split"
)

EXPECTED_GROUPS = {
    "train": 35,
    "val": 10,
    "test": 5,
}

SPLIT_DIRECTORIES = {
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
}

LABEL_DIRECTORIES = {
    "train": "labels/train",
    "val": "labels/val",
    "test": "labels/test",
}


def load_metadata():
    groups = defaultdict(list)

    metadata_files = sorted(
        (SOURCE / "metadata").glob("*.json")
    )

    if len(metadata_files) != 150:
        raise RuntimeError(
            f"Expected 150 metadata files, "
            f"found {len(metadata_files)}"
        )

    for path in metadata_files:
        data = json.loads(path.read_text())

        position = data["actual_pose"]["position"]

        x = round(position[0], 3)
        y = round(position[1], 3)

        groups[(x, y)].append(data)

    return groups


def assign_splits(groups):
    y_values = sorted({
        position[1]
        for position in groups
    })

    if len(y_values) != 10:
        raise RuntimeError(
            f"Expected 10 unique Y positions, "
            f"found {len(y_values)}"
        )

    y_indices = {
        value: index
        for index, value in enumerate(y_values)
    }

    assignments = {}

    for position, samples in groups.items():

        if len(samples) != 3:
            raise RuntimeError(
                f"Position {position} has "
                f"{len(samples)} samples instead of 3"
            )

        orientations = {
            tuple(
                round(value, 6)
                for value in sample["actual_pose"]["quaternion"]
            )
            for sample in samples
        }

        if len(orientations) != 3:
            raise RuntimeError(
                f"Position {position} does not have "
                "three unique orientations"
            )

        y_index = y_indices[position[1]]

        if y_index == 0:
            split = "test"

        elif y_index in (1, 2):
            split = "val"

        else:
            split = "train"

        for sample in samples:
            name = sample["sample"]
            assignments[name] = split

    return assignments


def create_directories():
    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT} already exists. "
            "Refusing to overwrite an existing dataset."
        )

    for directory in (
        "images/train",
        "images/val",
        "images/test",
        "labels/train",
        "labels/val",
        "labels/test",
    ):
        (OUTPUT / directory).mkdir(
            parents=True,
            exist_ok=True,
        )


def copy_dataset(assignments):
    counts = defaultdict(int)

    for name, split in sorted(assignments.items()):

        image_source = SOURCE / "images" / f"{name}.png"
        label_source = SOURCE / "labels" / f"{name}.txt"

        if not image_source.is_file():
            raise FileNotFoundError(image_source)

        if not label_source.is_file():
            raise FileNotFoundError(label_source)

        image_destination = (
            OUTPUT / SPLIT_DIRECTORIES[split] /
            image_source.name
        )

        label_destination = (
            OUTPUT / LABEL_DIRECTORIES[split] /
            label_source.name
        )

        shutil.copy2(image_source, image_destination)
        shutil.copy2(label_source, label_destination)

        counts[split] += 1

    return counts


def create_yaml():
    content = """path: .
train: images/train
val: images/val
test: images/test

nc: 3

names:
  0: red_cube
  1: blue_cylinder
  2: green_wall
"""

    (OUTPUT / "data.yaml").write_text(content)


def main():
    print("Loading dataset metadata...")

    groups = load_metadata()

    print("Unique XY positions:", len(groups))

    assignments = assign_splits(groups)

    group_counts = defaultdict(set)

    for name, split in assignments.items():
        parts = name.split("_")

        x_index = parts[1]
        y_index = parts[2]

        group_counts[split].add(
            (x_index, y_index)
        )

    for split, expected in EXPECTED_GROUPS.items():
        actual = len(group_counts[split])

        if actual != expected:
            raise RuntimeError(
                f"{split}: expected {expected} groups, "
                f"found {actual}"
            )

    print("\nCreating split directories...")

    create_directories()

    counts = copy_dataset(assignments)

    create_yaml()

    print("\n========== DATASET SPLIT ==========")

    for split in ("train", "val", "test"):
        print(
            f"{split}: "
            f"{counts[split]} images, "
            f"{len(group_counts[split])} XY positions"
        )

    print("\nTotal images:", sum(counts.values()))

    print("YOLO configuration:", OUTPUT / "data.yaml")

    print("\nDATASET SPLIT: PASSED")


if __name__ == "__main__":
    main()
