from pathlib import Path
import shutil

from huggingface_hub import snapshot_download

MODEL_ID = "Dream-org/Dream-v0-Instruct-7B"
OUTPUT_DIR = Path("./my_dream_with_klass")
KLASS_GENERATION_UTILS_PATH = Path("./klass/dream_klass.py")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=OUTPUT_DIR,
        local_dir_use_symlinks=False,
    )

    target = OUTPUT_DIR / "generation_utils.py"
    if target.exists():
        backup = OUTPUT_DIR / "generation_utils.py.bak"
        if not backup.exists():
            shutil.copy2(target, backup)

    shutil.copy2(KLASS_GENERATION_UTILS_PATH, target)

    print(f"Saved KLASS Dream model to {OUTPUT_DIR.resolve()}")
    print("Replaced generation_utils.py with KLASS version.")


if __name__ == "__main__":
    main()
