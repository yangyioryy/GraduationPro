"""Create a pinned ClinicalBERT class-prior artifact (requires transformers)."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from utils.clinical_prior import DEFAULT_MODEL_ID, DEFAULT_REVISION, generate_clinical_prior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--descriptions", type=Path, default=Path(__file__).resolve().parents[1] / "configs/ptbxl_class_descriptions.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    config = json.loads(args.descriptions.read_text(encoding="utf-8"))
    payload = generate_clinical_prior(config, model_id=args.model_id, revision=args.revision,
                                     device=args.device, max_length=args.max_length,
                                     local_files_only=args.local_files_only,
                                     cache_dir=str(args.cache_dir) if args.cache_dir else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(f"Saved real clinical prior {tuple(payload['embeddings'].shape)} to {args.output}")
    print(f"Model: {args.model_id}@{args.revision}; pooling: {payload['metadata']['pooling']}")


if __name__ == "__main__":
    main()
