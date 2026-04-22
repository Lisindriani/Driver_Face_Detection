"""Training script for driver expression detection with YOLOv8n."""

from pathlib import Path
import tempfile

from ultralytics import YOLO
import yaml


def main() -> None:
    """Train YOLOv8n on the driver expression dataset."""
    project_root = Path(__file__).resolve().parent
    data_yaml = project_root / "data.yaml"

    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_yaml}")

    with data_yaml.open("r", encoding="utf-8") as file:
        data_config = yaml.safe_load(file)

    dataset_root = project_root / str(data_config.get("path", "dataset"))
    data_config["path"] = str(dataset_root.resolve())

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    ) as temp_file:
        yaml.safe_dump(data_config, temp_file, sort_keys=False)
        resolved_data_yaml = temp_file.name

    model = YOLO("yolov8n.pt")

    model.train(
        data=resolved_data_yaml,
        epochs=100,
        imgsz=640,
        batch=16,
        patience=20,
        augment=True,
        fliplr=0.5,
        flipud=0.0,
        degrees=10,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        project=str(project_root / "runs" / "detect"),
        name="driver_expression",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
