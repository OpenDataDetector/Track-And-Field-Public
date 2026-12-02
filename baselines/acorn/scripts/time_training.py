"""Time 300 Acorn training updates after 20 warmup updates on a single GPU."""
import argparse
import hashlib
import inspect
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from acorn.stages.edge_classifier.models.interaction_gnn import InteractionGNN2
from pytorch_lightning import Callback, Trainer, seed_everything

CHECKPOINT_SHA256 = '2dfad4d56165aa722707ab1ff9b7184b36956296250926ea5887753296f5273a'


class TrainingTimer(Callback):
    def __init__(self, checkpoint):
        self.optimizer = checkpoint['optimizer_states'][0]
        self.scheduler = checkpoint['lr_schedulers'][0]
        self.forward_events = []

    def on_train_start(self, trainer, model):
        trainer.optimizers[0].load_state_dict(self.optimizer)
        trainer.lr_scheduler_configs[0].scheduler.load_state_dict(self.scheduler)

    def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
        if trainer.global_step == 20:
            self.hooks = [model.register_forward_pre_hook(self.before_forward),
                          model.register_forward_hook(self.after_forward)]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self.start = time.perf_counter()
        elif trainer.global_step == 320:
            torch.cuda.synchronize()
            self.seconds = time.perf_counter() - self.start
            self.peak = torch.cuda.max_memory_allocated()
            for hook in self.hooks:
                hook.remove()

    def before_forward(self, model, args):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        self.forward_events.append((start, end))
        start.record()

    def after_forward(self, model, args, output):
        self.forward_events[-1][1].record()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--graphs', required=True, help='Graph directory containing trainset/')
    parser.add_argument('--output', type=Path, help='Also save the result as JSON.')
    args = parser.parse_args()
    source = Path(inspect.getfile(InteractionGNN2)).resolve()
    try:
        subprocess.run(['git', 'ls-files', '--error-unmatch', '--', source.name], cwd=source.parent,
                       capture_output=True, check=True)
        acorn_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source.parent, text=True).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        acorn_commit = None
    seed_everything(42, workers=True)
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        parser.error('Expected the pinned Acorn hidden-128 checkpoint at step 1616000.')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    hp = dict(checkpoint['hyper_parameters'])
    assert hp['model'] == 'InteractionGNN2' and hp['hidden'] == 128 and checkpoint['global_step'] == 1616000
    hp.update(input_dir=args.graphs, data_split=[320, 0, 0])
    model = InteractionGNN2(hp)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    timer = TrainingTimer(checkpoint)
    trainer = Trainer(accelerator='gpu', devices=1, precision=hp['precision'], max_steps=320,
                      limit_val_batches=0, num_sanity_val_steps=0, callbacks=[timer], logger=False,
                      enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False)
    fit_started = datetime.now(timezone.utc).isoformat()  # noqa: UP017 (Acorn uses Python 3.10)
    trainer.fit(model)
    fit_finished = datetime.now(timezone.utc).isoformat()  # noqa: UP017 (Acorn uses Python 3.10)
    assert trainer.global_step == 320 and len(timer.forward_events) == 300
    result = json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, checkpoint_sha256=CHECKPOINT_SHA256,
                          acorn_commit=acorn_commit, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                          fit_started_utc=fit_started, fit_finished_utc=fit_finished,
                          graph_root=args.graphs, loader_workers=hp['num_workers'][0], warmup=20, steps=300,
                          elapsed_seconds=timer.seconds, mean_step_ms=1000*timer.seconds/300,
                          mean_forward_ms=sum(s.elapsed_time(e) for s,e in timer.forward_events)/300,
                          peak_allocated_GiB=timer.peak/2**30), indent=2)
    print(result)
    if args.output:
        args.output.write_text(result + '\n')


if __name__ == '__main__':
    main()
