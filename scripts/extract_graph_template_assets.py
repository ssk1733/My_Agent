import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen
from zipfile import ZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT_ROOT / "models" / "backbones" / "graph_template_predictor" / "graph_template_predictor"
CHECKPOINT = MODEL_ROOT / "model" / "train_all_model" / "uspto_full_graph_template_classifier.ckpt"
CHECKPOINT_SIZE = 1375504958
CHECKPOINT_SHA256 = "9ef292b6d725076816329e359287c6ef55e70d12e5f246cebd577ba8ea108676"
HUB = "https://huggingface.co"
REPOSITORY = "xiaoruiwang/ChemEnzyRetroPlanner_metadata"
REVISION = "b9ef6049d341bfc62d835f09ad6ce33b6f86b047"


def locate_archive(entries):
    candidates = [
        entry for entry in entries
        if entry.get("type") == "file"
        and entry["path"].endswith(".zip")
        and 1_300_000_000 <= entry["size"] < 1_400_000_000
    ]
    if len(candidates) != 1:
        raise ValueError("Could not identify the graph template archive in the pinned asset release.")
    return candidates[0]


def download_archive(destination):
    manifest_url = f"{HUB}/api/models/{REPOSITORY}/tree/{REVISION}"
    with urlopen(manifest_url, timeout=30) as response:
        asset = locate_archive(json.load(response))
    archive_url = f"{HUB}/{REPOSITORY}/resolve/{REVISION}/{quote(asset['path'])}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, prefix=".graph-template-", delete=False) as output:
        temporary = Path(output.name)
    try:
        expected = (asset.get("lfs") or {}).get("oid")
        actual = hashlib.sha256()
        with urlopen(archive_url, timeout=90) as response, temporary.open("wb") as output:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                output.write(block)
                actual.update(block)
        if temporary.stat().st_size != asset["size"] or (expected and actual.hexdigest() != expected):
            raise ValueError("Downloaded graph template archive failed its integrity check.")
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def install_checkpoint(archive, members):
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=CHECKPOINT.parent, prefix=".graph-template-", delete=False) as output:
        temporary = Path(output.name)
    try:
        for member, path in members:
            if path.suffix != ".ckpt" or member.file_size != CHECKPOINT_SIZE:
                continue
            checksum = hashlib.sha256()
            with archive.open(member) as source, temporary.open("wb") as output:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    output.write(block)
                    checksum.update(block)
            if checksum.hexdigest() == CHECKPOINT_SHA256:
                temporary.chmod(0o644)
                temporary.replace(CHECKPOINT)
                return
        raise ValueError("The archive does not contain the expected graph template checkpoint.")
    finally:
        if temporary.exists():
            temporary.unlink()


def extract_archive(path):
    with ZipFile(path) as archive:
        members = []
        for member in archive.infolist():
            if member.is_dir():
                continue
            path = PurePosixPath(member.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("The graph template archive contains an invalid member path.")
            members.append((member, path))

        install_checkpoint(archive, members)
        for member, path in members:
            if "data" not in path.parts or path.suffix not in {".csv", ".pkl", ".pickle", ".npy", ".json", ".pt"}:
                continue
            destination = MODEL_ROOT.joinpath(*path.parts[path.parts.index("data"):])
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, destination.open("wb") as output:
                shutil.copyfileobj(source, output)


def main():
    parser = argparse.ArgumentParser(description="Prepare the graph template model assets.")
    parser.add_argument("archive", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        download_archive(args.archive)
    else:
        extract_archive(args.archive)


if __name__ == "__main__":
    main()
