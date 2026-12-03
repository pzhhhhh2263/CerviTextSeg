"""Install the CerviTextSeg trainer-discovery shim into the active nnU-Net."""

from pathlib import Path
import shutil

import nnunetv2


def main() -> None:
    source = Path(__file__).parent / "nnunet_shim" / "CerviTextSegTrainer.py"
    destination = (
        Path(nnunetv2.__file__).resolve().parent
        / "training"
        / "nnUNetTrainer"
        / source.name
    )
    shutil.copy2(source, destination)
    print(f"Installed nnU-Net trainer shim: {destination}")


if __name__ == "__main__":
    main()
