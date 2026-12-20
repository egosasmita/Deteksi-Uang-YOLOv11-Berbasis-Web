import argparse
from pathlib import Path

from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "Indonesia Rupiah yolov11" / "data.yaml"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Melatih model YOLO11 untuk mendeteksi pecahan uang Rupiah."
    )
    parser.add_argument(
        "--model",
        default="yolo11n.pt",
        help="Model dasar YOLO11, misalnya yolo11n.pt atau yolo11s.pt.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Lokasi file data.yaml dataset.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="")
    parser.add_argument("--name", default="rupiah")
    return parser.parse_args()


def main():
    args = parse_args()
    data_yaml = args.data if args.data.is_absolute() else (BASE_DIR / args.data)
    data_yaml = data_yaml.resolve()

    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {data_yaml}\n"
            "Periksa letak folder dan file data.yaml."
        )

    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = BASE_DIR / model_path
    model_path = model_path.resolve()

    model = YOLO(str(model_path) if model_path.is_file() else args.model)

    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        device=args.device,
        project=str(BASE_DIR / "runs" / "detect"),
        name=args.name,
        exist_ok=True,
    )

    best_model = BASE_DIR / "runs" / "detect" / args.name / "weights" / "best.pt"
    metrics = model.val(data=str(data_yaml))

    print("\nTraining selesai.")
    print(f"Bobot terbaik: {best_model}")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print("\nUntuk memakai model hasil training:")
    print(f'$env:MODEL_PATH="{best_model}"')
    print("python app.py")


if __name__ == "__main__":
    main()
