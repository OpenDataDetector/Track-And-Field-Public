from pathlib import Path
from uuid import uuid4

import torch.distributed as dist
from hepattn.models.wrapper import ModelWrapper
from torch import nn
from tracking_core.eval import WORKING_POINTS, extra_working_points
from tracking_core.summary import SELECTIONS, TRACK_LEVELS, level_key

from .tracking_validation import ActsValidation


class ColliderMLModel(ModelWrapper):
    def __init__(
        self,
        name: str,
        model: nn.Module,
        lrs_config: dict,
        optimizer: str = "AdamW",
        mtl: bool = False,
        tracking_validation: dict | None = None,
    ):
        super().__init__(name, model, lrs_config, optimizer, mtl)
        self.tracking_validation = tracking_validation
        self.save_hyperparameters('tracking_validation')
        self._tracking_calls = 0
        self._acts_validation = None
        if tracking_validation is not None:
            required = {'raw_dir', 'output_dir', 'repo_dir', 'eval_python'}
            if not required <= tracking_validation.keys():
                raise ValueError(f'ACTS validation needs{sorted(required)}.')
            if tracking_validation.get('every_n_validations', 1) < 1:
                raise ValueError('Tracking validation cadence must be positive.')

    def on_validation_epoch_start(self):
        self._acts_validation = None
        if self.trainer.sanity_checking:
            return
        self._tracking_calls += 1
        config = self.tracking_validation
        if config is None or (self._tracking_calls - 1) % config.get('every_n_validations', 1):
            return
        distributed = dist.is_available() and dist.is_initialized()
        rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
        token = [uuid4().hex[:12] if rank == 0 else None]
        if distributed:
            dist.broadcast_object_list(token, src=0)
        directory = Path(config['output_dir']) / f'epoch-{self.current_epoch}-step-{self.global_step}-{token[0]}'
        self._acts_validation = ActsValidation(config, directory, rank, world)

    def tracking_step(self, predictions, inputs, targets, batch_idx):
        """Spool this batch's predicted probabilities (before truth-based loss matching) for the ACTS round."""
        if self._acts_validation is None:
            return
        final = predictions['final']
        if 'flow_sihit_assignment' not in final:
            raise ValueError('ACTS validation requires a silicon-hit tracking prediction head.')
        tracking_predictions = {'final': {key: final[key] for key in ('flow_valid', 'flow_sihit_assignment')}}
        sorter = getattr(self.model, 'sorter', None)
        if sorter is not None:
            # Dedicated sorting leaves masks in sorted-hit order. Restore input
            # order for both canonical hit IDs and the original target masks.
            order = inputs[f'sihit_{sorter.input_sort_field}'].argsort(dim=-1).argsort(dim=-1)
            masks = {}
            for key, value in final['flow_sihit_assignment'].items():
                indices = order.unsqueeze(1).expand_as(value) if value.ndim == 3 else order
                masks[key] = value.gather(-1, indices)
            tracking_predictions['final']['flow_sihit_assignment'] = masks
        self._acts_validation.add_batch(tracking_predictions, inputs, targets)

    def validation_step(self, batch, batch_idx=0):
        inputs, targets = batch
        outputs = self.model(inputs)
        predictions = self.model.predict({'final': outputs['final']})
        self.tracking_step(predictions, inputs, targets, batch_idx)
        del predictions
        losses, matched_targets = self.model.loss(outputs, targets)
        total_loss = self.aggregate_losses(losses, stage='val')
        self.log_metrics(self.model.predict({'final': outputs['final']}), matched_targets, 'val')
        return {'loss': total_loss, **outputs}

    def on_validation_epoch_end(self):
        distributed = dist.is_available() and dist.is_initialized()
        rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
        if self._acts_validation is None:
            if self.tracking_validation is not None and not self.trainer.sanity_checking:
                # Never let checkpointing or dashboards interpret a prior ACTS
                # score as a measurement of the current validation checkpoint.
                self.log('val/acts/evaluated', 0.0, on_step=False, on_epoch=True, sync_dist=False)
                points = [
                    None,
                    *extra_working_points(
                        WORKING_POINTS if self.tracking_validation.get('working_points', True) else None
                    ),
                ]
                levels = [
                    level_key(base, selection, point)
                    for base in TRACK_LEVELS
                    for selection in SELECTIONS
                    for point in points
                ]
                for level in levels:
                    for name in ('efficiency', 'fake_rate', 'duplicate_rate'):
                        self.log(
                            f'val/acts/{level}/{name}', float('nan'), on_step=False, on_epoch=True, sync_dist=False
                        )
            return
        error = None
        try:
            self._acts_validation.write_rank(
                {'epoch': self.current_epoch, 'global_step': self.global_step, 'name': self.name, 'rank': rank}
            )
        except Exception as exc:
            error = str(exc)
        errors = [None] * world
        if distributed:
            dist.all_gather_object(errors, error)
        else:
            errors[0] = error
        if any(errors):
            raise RuntimeError(f'ACTS prediction export failed:{errors}')
        payload = [None]
        if rank == 0:
            try:
                payload[0] = {'result': self._acts_validation.evaluate()}
            except Exception as exc:
                payload[0] = {'error': str(exc)}
        if distributed:
            dist.broadcast_object_list(payload, src=0)
        if 'error' in payload[0]:
            raise RuntimeError('ACTS validation failed: ' + payload[0]['error'])
        result = payload[0]['result']
        self.log('val/acts/evaluated', 1.0, on_step=False, on_epoch=True, sync_dist=False)
        self.log('val/acts/evaluated_step', float(self.global_step), on_step=False, on_epoch=True, sync_dist=False)
        names = {
            'trackeff_vs_eta': 'efficiency',
            'fakeRatio_vs_phi': 'fake_rate',
            'duplicationRatio_vs_phi': 'duplicate_rate',
        }
        for level, counters in result['counts'].items():
            for source, name in names.items():
                counts = counters[source]
                value = counts['accepted'] / counts['total'] if counts['total'] else float('nan')
                self.log(f'val/acts/{level}/{name}', value, on_step=False, on_epoch=True, sync_dist=False)
                for kind in ('accepted', 'total'):
                    self.log(
                        f'val/acts/{level}/{name}_{kind}',
                        float(counts[kind]),
                        on_step=False,
                        on_epoch=True,
                        sync_dist=False,
                    )
        self.log('val/acts/seconds', result['seconds'], on_step=False, on_epoch=True, sync_dist=False)
        self._acts_validation = None

    def on_save_checkpoint(self, checkpoint):
        checkpoint['tracking_validation_calls'] = self._tracking_calls

    def on_load_checkpoint(self, checkpoint):
        self._tracking_calls = checkpoint.get('tracking_validation_calls', 0)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        inputs, _targets = batch
        outputs = self.model(inputs)
        return {"outputs": outputs, "preds": self.model.predict(outputs)}
