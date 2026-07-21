# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

"""CCM pre-training on frozen runtime complexity features."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, SequentialSampler

from RLUpdate.src.complexity import CountingComplexityModule
from RLUpdate.src.reward import compute_image_complexity_from_targets
from RLUpdate.train.config import log_dir, save_checkpoint_artifact, with_artifact_provenance, write_final_report, write_train_log

if TYPE_CHECKING:
    from RLUpdate.train.config import TrainConfig


def _move_targets_to_device(targets: list[dict[str, Any]], device: torch.device) -> list[dict[str, Any]]:
    """Move tensor target fields to the pre-training device."""
    return [
        {key: value.to(device) if torch.is_tensor(value) else value for key, value in target.items()}
        for target in targets
    ]


def _build_ccm_dataloader(
    *,
    dataset_dir: str,
    model_size: str,
    image_set: str,
    batch_size: int,
    num_workers: int,
    device: str,
    pretrain_weights: str,
):
    """Build a COCO dataloader plus the frozen detector wrapper used for feature extraction."""
    from RLUpdate.src.modeling import build_model_wrapper
    from rfdetr.datasets import build_dataset
    from rfdetr.util import misc as utils

    wrapper = build_model_wrapper(
        model_size,
        num_classes=90,
        pretrain_weights=pretrain_weights,
        device=device,
    )
    model_args = wrapper.model.args
    model_args.dataset_file = "coco"
    model_args.dataset_dir = str(dataset_dir)
    model_args.coco_path = str(dataset_dir)
    model_args.device = str(device)
    model_args.batch_size = int(batch_size)
    model_args.num_workers = int(num_workers)
    model_args.square_resize_div_64 = True

    dataset = build_dataset(image_set=image_set, args=model_args, resolution=wrapper.model.resolution)
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        sampler=SequentialSampler(dataset),
        drop_last=False,
        collate_fn=utils.collate_fn,
        num_workers=int(num_workers),
    )
    return loader, wrapper


def _extract_ccm_features(
    wrapper,
    samples,
    targets: list[dict[str, Any]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract the same complexity_input memory that LWDETR passes to the RL controller."""
    from rfdetr.models.transformer import flatten_multi_level_features

    model = wrapper.model.model
    model.eval()
    with torch.no_grad():
        features, _ = model.backbone(samples)
        srcs = []
        masks = []
        for feature in features:
            src, mask = feature.decompose()
            srcs.append(src)
            masks.append(mask)
        complexity_memory, _, _, complexity_spatial_shapes = flatten_multi_level_features(srcs, masks=masks)
        complexity_token_count = int(complexity_spatial_shapes[0].prod().item())
        complexity_memory = complexity_memory[:, :complexity_token_count, :].detach()
        complexity_spatial_shapes = complexity_spatial_shapes[:1].detach()

    complexity_target = compute_image_complexity_from_targets(targets).to(device)
    return complexity_memory, complexity_spatial_shapes, complexity_target


def _build_ccm(model_size: str, device: torch.device) -> CountingComplexityModule:
    """Build a CCM with detector hidden size matching the selected RF-DETR variant."""
    from RLUpdate.src.modeling import get_model_spec

    detector_hidden_dim = int(get_model_spec(model_size).config_cls()().hidden_dim)
    return CountingComplexityModule(
        in_channels=detector_hidden_dim,
        hidden_channels=256,
        embedding_dim=8,
    ).to(device)


def _compute_pretrain_losses(
    ccm: CountingComplexityModule,
    complexity_memory: torch.Tensor,
    complexity_spatial_shapes: torch.Tensor,
    targets: list[dict[str, Any]],
    complexity_target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute CCM aux and scalar-complexity regression losses for one batch."""
    ccm_output = ccm(complexity_memory, spatial_shapes=complexity_spatial_shapes, targets=None)
    embedding = ccm_output.embedding

    aux_targets = ccm._compute_aux_targets(targets)
    if aux_targets is None:
        aux_loss = torch.zeros((), device=embedding.device)
    else:
        aux_loss = F.mse_loss(ccm.aux_head(embedding), aux_targets.to(embedding.device))

    complexity_pred = ccm.complexity_head(embedding.detach()).squeeze(-1)
    complexity_loss = F.mse_loss(complexity_pred, complexity_target.to(embedding.device))
    return aux_loss, complexity_loss


def _train_ccm_epoch(
    ccm: CountingComplexityModule,
    wrapper,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Train CCM for one epoch while keeping detector feature extraction frozen."""
    ccm.train()
    total_aux_loss = 0.0
    total_complexity_loss = 0.0
    batch_count = 0
    batch_limit = max_batches if max_batches is not None else len(loader)

    for samples, targets in itertools.islice(loader, int(batch_limit)):
        samples = samples.to(device)
        moved_targets = _move_targets_to_device(targets, device)
        complexity_memory, complexity_spatial_shapes, complexity_target = _extract_ccm_features(
            wrapper,
            samples,
            moved_targets,
            device,
        )
        aux_loss, complexity_loss = _compute_pretrain_losses(
            ccm,
            complexity_memory,
            complexity_spatial_shapes,
            moved_targets,
            complexity_target,
        )
        total_loss = aux_loss + complexity_loss

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(ccm.parameters(), max_norm=1.0)
        optimizer.step()

        total_aux_loss += float(aux_loss.item())
        total_complexity_loss += float(complexity_loss.item())
        batch_count += 1

    count = max(1, batch_count)
    return {
        "aux_loss": total_aux_loss / count,
        "complexity_loss": total_complexity_loss / count,
        "total_loss": (total_aux_loss + total_complexity_loss) / count,
    }


@torch.no_grad()
def _validate_ccm(
    ccm: CountingComplexityModule,
    wrapper,
    loader: DataLoader,
    device: torch.device,
    *,
    max_batches: int,
) -> dict[str, float]:
    """Validate CCM scalar and aux targets on a held-out loader subset."""
    ccm.eval()
    total_aux_loss = 0.0
    total_complexity_loss = 0.0
    batch_count = 0

    for samples, targets in itertools.islice(loader, int(max_batches)):
        samples = samples.to(device)
        moved_targets = _move_targets_to_device(targets, device)
        complexity_memory, complexity_spatial_shapes, complexity_target = _extract_ccm_features(
            wrapper,
            samples,
            moved_targets,
            device,
        )
        aux_loss, complexity_loss = _compute_pretrain_losses(
            ccm,
            complexity_memory,
            complexity_spatial_shapes,
            moved_targets,
            complexity_target,
        )
        total_aux_loss += float(aux_loss.item())
        total_complexity_loss += float(complexity_loss.item())
        batch_count += 1

    count = max(1, batch_count)
    return {
        "aux_loss": total_aux_loss / count,
        "complexity_loss": total_complexity_loss / count,
        "total_loss": (total_aux_loss + total_complexity_loss) / count,
    }


def _checkpoint_payload(
    *,
    ccm: CountingComplexityModule,
    model_size: str,
    epoch: int,
    train_metrics: dict[str, float],
    val_metrics: dict[str, float] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "complexity_module": ccm.state_dict(),
        "model_size": model_size,
        "epoch": int(epoch),
        "train_metrics": train_metrics,
    }
    if val_metrics is not None:
        payload["val_metrics"] = val_metrics
    return payload


def run_ccm_pretrain(config: "TrainConfig") -> dict[str, Any]:
    """Run independent CCM pre-training and save a loadable CCM checkpoint."""
    device = torch.device(config.runtime.device)
    ccm_cfg = config.ccm_pretrain
    output_dir = log_dir(config)

    train_loader, wrapper = _build_ccm_dataloader(
        dataset_dir=str(config.dataset.dir),
        model_size=config.model.size,
        image_set="train",
        batch_size=ccm_cfg.batch_size,
        num_workers=config.runtime.num_workers,
        device=str(device),
        pretrain_weights=config.model.base_detector_pth,
    )
    val_loader, _ = _build_ccm_dataloader(
        dataset_dir=str(config.dataset.dir),
        model_size=config.model.size,
        image_set="val",
        batch_size=ccm_cfg.batch_size,
        num_workers=config.runtime.num_workers,
        device=str(device),
        pretrain_weights=config.model.base_detector_pth,
    )

    ccm = _build_ccm(config.model.size, device)
    optimizer = torch.optim.AdamW(
        ccm.parameters(),
        lr=float(ccm_cfg.learning_rate),
        weight_decay=float(ccm_cfg.weight_decay),
    )

    best_val_loss = float("inf")
    best_checkpoint_path = None
    train_metrics: dict[str, float] = {}
    val_metrics: dict[str, float] | None = None

    for epoch in range(1, int(ccm_cfg.epochs) + 1):
        train_metrics = _train_ccm_epoch(
            ccm,
            wrapper,
            train_loader,
            optimizer,
            device,
            max_batches=ccm_cfg.train_batches,
        )
        should_validate = epoch % int(ccm_cfg.swap_test_interval) == 0 or epoch == int(ccm_cfg.epochs)
        if should_validate:
            val_metrics = _validate_ccm(
                ccm,
                wrapper,
                val_loader,
                device,
                max_batches=ccm_cfg.val_batches,
            )
            checkpoint_path = output_dir / f"ccm_epoch_{epoch}.pth"
            save_checkpoint_artifact(
                checkpoint_path,
                config,
                _checkpoint_payload(
                    ccm=ccm,
                    model_size=config.model.size,
                    epoch=epoch,
                    train_metrics=train_metrics,
                    val_metrics=val_metrics,
                ),
            )
            if val_metrics["total_loss"] < best_val_loss:
                best_val_loss = val_metrics["total_loss"]
                best_checkpoint_path = checkpoint_path

        log_entry = {
            "mode": "ccm_pretrain",
            "epoch": epoch,
            "train_aux_loss": train_metrics["aux_loss"],
            "train_complexity_loss": train_metrics["complexity_loss"],
            "train_total_loss": train_metrics["total_loss"],
        }
        if val_metrics is not None:
            log_entry.update(
                {
                    "val_aux_loss": val_metrics["aux_loss"],
                    "val_complexity_loss": val_metrics["complexity_loss"],
                    "val_total_loss": val_metrics["total_loss"],
                }
            )
        write_train_log(config, log_entry)

    final_checkpoint = output_dir / "ccm_pretrained.pth"
    save_checkpoint_artifact(
        final_checkpoint,
        config,
        _checkpoint_payload(
            ccm=ccm,
            model_size=config.model.size,
            epoch=int(ccm_cfg.epochs),
            train_metrics=train_metrics,
            val_metrics=val_metrics,
        ),
    )

    report = with_artifact_provenance(config, {
        "status": "completed",
        "mode": "ccm_pretrain",
        "output_dir": str(output_dir),
        "best_checkpoint": str(best_checkpoint_path or final_checkpoint),
        "final_checkpoint": str(final_checkpoint),
        "final_train_aux_loss": train_metrics.get("aux_loss", 0.0),
        "final_train_complexity_loss": train_metrics.get("complexity_loss", 0.0),
        "final_train_total_loss": train_metrics.get("total_loss", 0.0),
    })
    if val_metrics is not None:
        report.update(
            {
                "final_val_aux_loss": val_metrics["aux_loss"],
                "final_val_complexity_loss": val_metrics["complexity_loss"],
                "final_val_total_loss": val_metrics["total_loss"],
            }
        )
    write_final_report(config, report)
    return report


__all__ = [
    "run_ccm_pretrain",
    "_compute_pretrain_losses",
    "_extract_ccm_features",
    "_train_ccm_epoch",
    "_validate_ccm",
]
