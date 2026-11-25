"""Train and resume the constraint Transformer on one CUDA device."""

import argparse
import hashlib
from importlib import import_module
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from project.ml.initial_placement.transformer_dataset import LayoutDataset


def worker_init(_):
    torch.set_num_threads(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', default='v020_refined_reference')
    parser.add_argument('--data', type=Path, default=Path(__file__).parent / 'data/transformer')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--validation-limit', type=int, default=2048)
    parser.add_argument('--train-limit', type=int)
    parser.add_argument('--seed', type=int, default=20261121)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--patience', type=int, default=3, help='Early stop after minimum eight epochs without improvement')
    parser.add_argument('--small', action='store_true', help='Small architecture for integration checks')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error('Epochs and batch size must be positive; workers nonnegative')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device('cpu' if args.cpu else 'cuda:0')
    if device.type == 'cuda' and torch.cuda.device_count() != 1:
        raise ValueError('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    versions = Path(__file__).parent / 'experiments/versions'
    version = (versions / args.version).resolve()
    if version.parent != versions.resolve() or not (version / 'DESIGN.md').is_file():
        parser.error('--version must name an existing version with DESIGN.md')
    package = f'project.ml.initial_placement.experiments.versions.{version.name}'
    args.output = args.output or version / 'checkpoints'
    if list((version / 'runs').glob('*/config.json')) and args.output.resolve() == (version / 'checkpoints').resolve():
        raise ValueError('Archived default weights are immutable; choose another output or version')
    args.output.mkdir(parents=True, exist_ok=True)
    model_path, last_path = args.output / 'model.pt', args.output / 'last.pt'
    if not args.resume and (model_path.exists() or last_path.exists()):
        raise ValueError('Output exists. Use --resume or a separate output')
    input_module = import_module('.input', package)
    model_module = import_module('.model', package)
    objective = import_module('.loss', package).objective
    config = dict(width=64, heads=4, encoder_layers=2, decoder_layers=1, feedforward=128) if args.small else model_module.DEFAULT_CONFIG
    model = model_module.PlacementTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    training = LayoutDataset(args.data, 'training', args.train_limit, package=package)
    validation = LayoutDataset(args.data, 'validation', args.validation_limit, package=package)
    if {r['sha256'] for r in training.records} & {r['sha256'] for r in validation.records}:
        raise ValueError('Training and internal validation shards overlap')
    loader_args = dict(batch_size=args.batch_size, num_workers=args.workers, collate_fn=input_module.collate,
                       pin_memory=device.type == 'cuda', worker_init_fn=worker_init,
                       persistent_workers=args.workers > 0)
    generator = torch.Generator()
    train_loader = DataLoader(training, shuffle=True, generator=generator, **loader_args)
    validation_loader = DataLoader(validation, shuffle=False, **loader_args)
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in version.glob('*.py')}
    for p in (Path(__file__), Path(__file__).with_name('transformer_dataset.py')):
        sources[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    history = []
    start_epoch, best = 0, float('inf')
    if args.resume:
        if not model_path.is_file():
            raise ValueError('Resume requires model.pt and last.pt from the same training run')
        state = torch.load(last_path, map_location=device)
        if state['source_sha256'] != sources or state['config'] != config:
            raise ValueError('Resume sources/config differ from checkpoint')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        start_epoch, best, history = state['epoch'], state['best'], state['history']
        selected = torch.load(model_path, map_location='cpu', weights_only=True)
        best = min(best, selected['internal_validation_loss'])
    metadata = dict(config=config, parameters=sum(p.numel() for p in model.parameters()),
                    training_samples=len(training), internal_validation_samples=len(validation),
                    clean_internal_validation_layouts=validation.clean_internal_validation_layouts,
                    excluded_shared_geometry_layouts=validation.excluded_validation_layouts,
                    split_audit_sha256=validation.split_audit_sha256,
                    training_shards=training.records, internal_validation_shards=validation.records,
                    seed=args.seed, device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
                    torch=str(torch.__version__), cuda=torch.version.cuda, source_sha256=sources,
                    arguments={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()})
    print(json.dumps({k: metadata[k] for k in ('parameters', 'training_samples', 'internal_validation_samples', 'gpu') }), flush=True)
    start = time.time()
    elapsed_before = history[-1]['elapsed_seconds'] if history else 0
    total_steps = len(train_loader) * args.epochs
    for epoch in range(start_epoch, args.epochs):
        generator.manual_seed(args.seed + epoch)
        model.train()
        sums = {}
        batches = 0
        geometry_weight = min(1.0, max(0.0, (epoch - 2) / 5))
        for step, batch in enumerate(train_loader):
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            global_step = epoch * len(train_loader) + step
            warmup = min(1.0, (global_step + 1) / min(500, max(1, total_steps // 10)))
            decay = 0.1 + 0.9 * (1 + math.cos(math.pi * global_step / total_steps)) / 2
            for group in optimizer.param_groups:
                group['lr'] = 2e-4 * warmup * decay
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                prediction = model(batch)
            loss, metrics = objective(prediction, batch, geometry_weight)
            if not torch.isfinite(loss):
                raise ValueError(f'Non-finite loss at epoch {epoch+1} step {step}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            for key, value in metrics.items():
                sums[key] = sums.get(key, 0) + value
            batches += 1
            if step % 25 == 0:
                print(json.dumps(dict(epoch=epoch+1, step=step, steps=len(train_loader),
                                      loss=metrics['loss'], geometry_weight=geometry_weight,
                                      elapsed_seconds=round(elapsed_before+time.time()-start),
                                      gpu_peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 2) if device.type == 'cuda' else 0)), flush=True)
        model.eval()
        validation_metrics = {}
        validation_batches = 0
        with torch.inference_mode():
            for batch in validation_loader:
                batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    prediction = model(batch)
                _, metrics = objective(prediction, batch, 1.0)
                for key, value in metrics.items():
                    validation_metrics[key] = validation_metrics.get(key, 0) + value
                validation_batches += 1
        record = dict(epoch=epoch+1, geometry_weight=geometry_weight,
                      train={key: value/batches for key, value in sums.items()},
                      validation={key: value/validation_batches for key, value in validation_metrics.items()},
                      elapsed_seconds=elapsed_before+time.time()-start)
        history.append(record)
        score = record['validation']['loss']
        if math.isfinite(score) and score < best:
            best = score
            temporary = model_path.with_suffix('.partial')
            torch.save(dict(config=config, model={key: value.detach().cpu() for key, value in model.state_dict().items()},
                            epoch=epoch+1, internal_validation_loss=best, source_sha256=sources), temporary)
            temporary.replace(model_path)
        temporary = last_path.with_suffix('.partial')
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch+1,
                        best=best, history=history, config=config, source_sha256=sources), temporary)
        temporary.replace(last_path)
        report = dict(metadata, history=history, best_internal_validation_loss=best,
                      checkpoint_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest())
        pending = args.output / 'model.training.partial'
        pending.write_text(json.dumps(report, indent=2) + '\n')
        pending.replace(args.output / 'model.training.json')
        print('EPOCH_COMPLETE ' + json.dumps(record), flush=True)
        best_epoch = min(history, key=lambda entry: entry['validation']['loss'])['epoch']
        if epoch + 1 >= 8 and epoch + 1 - best_epoch >= args.patience:
            print(f'EARLY_STOP best_epoch={best_epoch}', flush=True)
            break
    print('TRAINING_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
