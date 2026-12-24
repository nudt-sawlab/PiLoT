# PixLib

PiLoT uses PixLib to load query images, extract features and refine camera poses.

| Directory | Contents |
| --- | --- |
| [datasets](./datasets/view.py) | Image loading, resizing and cropping |
| [models](./models/) | Feature extractors and pose refiners built on [BaseModel](./models/base_model.py) |
| [geometry](./geometry/) | Camera models, pose transforms and feature interpolation |
| [utils](./utils/experiments.py) | Checkpoint loading and experiment utilities |

The [demo configurations](../../configs/demos/) specify the cameras, feature extractor and optimizer. See the [PiLoT README](../../README.md) for installation and inference commands.

For training, use the [train branch](https://github.com/nudt-sawlab/PiLoT/tree/train). It contains the [dataset loaders](https://github.com/nudt-sawlab/PiLoT/tree/train/dataset), [training configuration](https://github.com/nudt-sawlab/PiLoT/tree/train/configs/train) and training entry point.
