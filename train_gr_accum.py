"""Train the T5 GR model on the initial documents, single-GPU version of upstream DOME's
scripts/train_gr.py (GR/DOME, git 5f6d2bc).

Same data, model, optimizer, lr schedule and defaults as upstream. Two changes, both needed to
run the 8-GPU recipe on one 3090:

1. Gradient accumulation (--grad_accum, default 8): 8 x 128 = 1,024 samples per optimizer step,
   the upstream effective batch (128 per GPU x 8 GPUs). The lr schedule counts optimizer steps.
2. Resume: the full training state is saved after every epoch to <output_dir>/resume and
   loaded on restart, so a crash costs at most one epoch.

Launch (bf16; Accelerator() alone would default to fp32 here):
  accelerate launch --mixed_precision bf16 --num_processes 1 train_gr_accum.py \
      --data_dir ../DOME/data/nq320k --model_path ../huggingface/t5-large \
      --output_dir data/output/t5-large-dome-gr
"""
import argparse
import json
import math
import os
import sys
import time

import torch
from accelerate import Accelerator
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

DOME_DIR: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'DOME')
sys.path.insert(0, DOME_DIR)
from dome.data import GRDataset, build_train_pairs  # noqa: E402
from dome.utils import add_docid_tokens, load_docid_map, read_json, set_seed, write_json  # noqa: E402


def lr_lambda(warmup: int, total: int, min_ratio: float):
    """Upstream schedule: linear warmup, then linear decay to min_ratio."""
    def f(step: int) -> float:
        if step < warmup:
            return step / max(1, warmup)
        return max(min_ratio, 1.0 - (step - warmup) / max(1, total - warmup))
    return f


def main() -> None:
    p: argparse.ArgumentParser = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='data/nq320k')
    p.add_argument('--model_path', default='t5-large')
    p.add_argument('--output_dir', default='output/gr-t5-large')
    p.add_argument('--id_num', type=int, default=128)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--grad_accum', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--warmup_ratio', type=float, default=0.2)
    p.add_argument('--min_lr_ratio', type=float, default=5e-4)
    p.add_argument('--max_len', type=int, default=32)
    p.add_argument('--save_interval', type=int, default=5)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max_batches', type=int, default=None, help='smoke test: stop each epoch early')
    p.add_argument('--log_every', type=int, default=200, help='batches between progress lines')
    args: argparse.Namespace = p.parse_args()

    set_seed(args.seed)
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    acc: Accelerator = Accelerator(gradient_accumulation_steps=args.grad_accum)
    resume_dir: str = os.path.join(args.output_dir, 'resume')
    if acc.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
        write_json(os.path.join(args.output_dir, 'args.json'),
                   {**vars(args), 'mixed_precision': acc.mixed_precision}, indent=2)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_path)
    add_docid_tokens(tokenizer, model, args.id_num)

    d: str = args.data_dir
    docid_map: dict = load_docid_map([os.path.join(d, 'corpus_docids_rq_1.json')])
    pairs: list = build_train_pairs(read_json(os.path.join(d, 'corpus1.json')), 0,
                                    read_json(os.path.join(d, 'train1.json.qg.json')),
                                    read_json(os.path.join(d, 'train1.json')))
    dataset: GRDataset = GRDataset(pairs, docid_map, tokenizer, args.max_len)
    acc.print(f'training pairs: {len(dataset)}  precision: {acc.mixed_precision}  '
              f'effective batch: {args.batch_size * args.grad_accum * acc.num_processes}')
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                                         collate_fn=GRDataset.collate_fn, num_workers=args.num_workers)

    optimizer: AdamW = AdamW(model.parameters(), lr=args.lr)
    model, optimizer, loader = acc.prepare(model, optimizer, loader)
    batches_per_epoch: int = min(len(loader), args.max_batches or len(loader))
    steps_per_epoch: int = math.ceil(batches_per_epoch / args.grad_accum)
    total: int = steps_per_epoch * args.epochs
    scheduler: LambdaLR = LambdaLR(optimizer, lr_lambda(int(args.warmup_ratio * total), total, args.min_lr_ratio))
    acc.register_for_checkpointing(scheduler)

    start_epoch: int = 0
    marker: str = os.path.join(resume_dir, 'next_epoch.json')
    if os.path.exists(marker):
        acc.load_state(resume_dir)
        with open(marker) as f:
            start_epoch = json.load(f)['next_epoch']
        acc.print(f'resumed from {resume_dir}: starting at epoch {start_epoch}')

    for epoch in range(start_epoch, args.epochs):
        model.train()
        loss_sum: float = 0.0
        n: int = 0
        t0: float = time.time()
        batch: dict
        for batch in loader:
            if n >= batches_per_epoch:
                break
            with acc.accumulate(model):
                loss = model(**batch).loss
                acc.backward(loss)
                if acc.sync_gradients:
                    acc.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if acc.sync_gradients:
                    scheduler.step()
                optimizer.zero_grad()
            loss_sum += loss.item()
            n += 1
            if n % args.log_every == 0 or n == batches_per_epoch:
                el: float = time.time() - t0
                acc.print(f'PROGRESS epoch {epoch + 1}/{args.epochs} batch {n}/{batches_per_epoch} '
                          f'loss {loss_sum / n:.4f} lr {scheduler.get_last_lr()[0]:.2e} '
                          f'epoch_elapsed {el:.0f}s s_per_batch {el / n:.3f}', flush=True)
        acc.wait_for_everyone()
        if acc.is_main_process:
            with open(os.path.join(args.output_dir, 'log.txt'), 'a') as f:
                f.write(f'epoch {epoch}: loss {loss_sum / max(1, n):.4f} time {time.time() - t0:.0f}s\n')
            if (epoch + 1) % args.save_interval == 0 or epoch + 1 == args.epochs:
                save_dir: str = os.path.join(args.output_dir,
                                             'final' if epoch + 1 == args.epochs else f'epoch{epoch}')
                acc.unwrap_model(model).save_pretrained(save_dir)
                tokenizer.save_pretrained(save_dir)
        acc.save_state(resume_dir)
        if acc.is_main_process:
            with open(marker, 'w') as f:
                json.dump({'next_epoch': epoch + 1}, f)
        acc.print(f'EPOCH_DONE {epoch + 1}/{args.epochs} time {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
