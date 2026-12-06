#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Resolve and verify the released CUDA worker image."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

PREFIX = "synophoto-cuda-image.tar.gz.part-"
MANIFEST = "image-manifest.json"
IMAGE = "synophoto-cuda:2"
IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}\Z")
HASH = re.compile(r"[0-9a-f]{64}\Z")
CHUNK_LIMIT = 1024**3
REFERENCE = re.compile(r"docker\.io/[a-z0-9][a-z0-9_-]*/synophoto-cuda@sha256:[0-9a-f]{64}\Z")


def image_info(image):
    result = subprocess.run(["docker", "image", "inspect", image],
                            capture_output=True, text=True, timeout=30,
                            env=dict(os.environ, LC_ALL="C"))
    if result.returncode:
        if "No such image" in result.stderr or "No such object" in result.stderr:
            return None
        raise RuntimeError("docker image inspect failed: " + result.stderr.strip())
    return json.loads(result.stdout)[0]


def verify_image(info, expected=None):
    if not info or not IMAGE_ID.fullmatch(info.get("Id", "")):
        raise ValueError("invalid Docker image identity")
    if info.get("Os") != "linux" or info.get("Architecture") != "amd64":
        raise ValueError("expected Linux x86-64 CUDA image")
    if expected and info["Id"] != expected:
        raise ValueError("Docker image identity does not match release")
    return info["Id"]


def hash_file(path):
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(block)
            h.update(block)
    return size, h.hexdigest()


def validate_manifest(doc):
    if not isinstance(doc, dict) or doc.get("schema") not in (1, 2):
        raise ValueError("unsupported image manifest")
    if not isinstance(doc.get("image_id"), str) or not IMAGE_ID.fullmatch(doc["image_id"]):
        raise ValueError("invalid image manifest identity")
    if doc.get("platform") != "linux/amd64":
        raise ValueError("unsupported image platform")
    if doc["schema"] == 2:
        if not isinstance(doc.get("reference"), str) or not REFERENCE.fullmatch(doc["reference"]):
            raise ValueError("expected digest-pinned Docker Hub worker image")
        return doc
    if doc.get("image_tag") != IMAGE:
        raise ValueError("unsupported image tag")
    parts = doc.get("parts")
    if not isinstance(parts, list) or not 1 <= len(parts) <= 64:
        raise ValueError("invalid image part count")
    for i, part in enumerate(parts):
        if (not isinstance(part, dict) or part.get("name") != PREFIX + "%03d" % i
                or type(part.get("size")) is not int or not 0 < part["size"] <= CHUNK_LIMIT
                or not isinstance(part.get("sha256"), str) or not HASH.fullmatch(part["sha256"])):
            raise ValueError("invalid image part descriptor")
    return doc


def create_manifest(directory, image):
    identity = verify_image(image_info(image))
    parts = []
    for path in sorted(directory.glob(PREFIX + "*")):
        if not path.is_file() or path.is_symlink():
            raise ValueError("invalid image bundle part: " + str(path))
        size, checksum = hash_file(path)
        parts.append(dict(name=path.name, size=size, sha256=checksum))
    return validate_manifest(dict(schema=1, image_tag=IMAGE, image_id=identity,
                                  platform="linux/amd64", parts=parts))


def read_manifest(path):
    return validate_manifest(json.loads(path.read_text()))


def verified_parts(doc, directory):
    paths = []
    for part in doc["parts"]:
        path = directory / part["name"]
        if not path.is_file() or path.is_symlink():
            raise ValueError("missing image bundle part: " + str(path))
        if path.stat().st_size != part["size"]:
            raise ValueError("image part size mismatch: " + path.name)
        size, checksum = hash_file(path)
        if size != part["size"] or checksum != part["sha256"]:
            raise ValueError("image part SHA-256 mismatch: " + path.name)
        paths.append(path)
    return paths


def load_parts(paths):
    with subprocess.Popen(["cat", *map(str, paths)], stdout=subprocess.PIPE) as source:
        try:
            subprocess.run(["docker", "load"], stdin=source.stdout,
                           timeout=1800, check=True)
            source.stdout.close()
            if source.wait(timeout=30):
                raise RuntimeError("reading Docker image bundle failed")
        finally:
            if source.stdout:
                source.stdout.close()
            if source.poll() is None:
                source.kill()
                source.wait()


def ensure_image(manifest, directory=None, offline=False):
    doc = read_manifest(manifest)
    identity = doc["image_id"]
    local = image_info(identity)
    if local is not None:
        return verify_image(local, identity)
    if doc["schema"] == 2:
        if offline:
            raise RuntimeError("required release image is not installed; import it with docker load")
        subprocess.run(["docker", "pull", "--platform", doc["platform"], doc["reference"]],
                       timeout=1800, check=True)
        return verify_image(image_info(doc["reference"]), identity)
    load_parts(verified_parts(doc, directory or manifest.parent))
    return verify_image(image_info(identity), identity)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    create = sub.add_parser("create")
    create.add_argument("directory", type=Path)
    create.add_argument("--image", default=IMAGE)
    create.add_argument("--output", type=Path, required=True)
    publish = sub.add_parser("publish-manifest")
    publish.add_argument("--image", default=IMAGE)
    publish.add_argument("--reference", required=True)
    publish.add_argument("--output", type=Path, required=True)
    load = sub.add_parser("load")
    load.add_argument("manifest", type=Path)
    load.add_argument("directory", type=Path, nargs="?")
    load.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    if args.action == "create":
        doc = create_manifest(args.directory, args.image)
        args.output.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    elif args.action == "publish-manifest":
        doc = validate_manifest(dict(schema=2, image_id=verify_image(image_info(args.image)),
                                     platform="linux/amd64", reference=args.reference))
        args.output.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    else:
        print(ensure_image(args.manifest, args.directory, offline=args.offline), flush=True)


if __name__ == "__main__":
    main()
