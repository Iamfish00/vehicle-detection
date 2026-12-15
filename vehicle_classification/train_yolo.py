"""Train a custom YOLO dataset using the shared training command."""

if __name__ == "__main__":
    if __package__:
        from .train_bdd100k import main
    else:
        from train_bdd100k import main
    main(data="dataset/data.yaml", name="vehicle_detection", epochs=100)
