# ------------------------------------------------------------------------

# ------------------------------------------------------------------------

"""在冻结检测器运行时特征上进行既有 CCM 的独立预训练。

该路径只学习复杂度表征，不接入 Catalog、Pair 奖励或 PPO；这样它可以作为 TierPPO
的可选初始化，同时不改变本轮固定 Pair 路由设计。
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, SequentialSampler

from RLUpdate.policy.complexity_targets import compute_image_complexity_from_targets
from RLUpdate.progress_reporting import BatchProgressReporter
from RLUpdate.train.config import log_dir, save_checkpoint_artifact, with_artifact_provenance, write_final_report, write_train_log

if TYPE_CHECKING:
    from RLUpdate.train.config import TrainConfig


def _move_targets_to_device(targets: list[dict[str, Any]], device: torch.device) -> list[dict[str, Any]]:
    """将标注中的张量字段移动到预训练设备，保留非张量元数据。"""
    return [
        {key: value.to(device) if torch.is_tensor(value) else value for key, value in target.items()}
        for target in targets
    ]


def _build_feature_wrapper(
    model_size: str,
    device: str,
    pretrain_weights: str,
    backbone_modules_pth: str,
):
    """构建检测器包装器并严格加载所选压缩 Encoder 检查点。

    CCM 预训练必须在 TierPPO 实际看到的特征上进行：base 检测器加压缩 backbone
    工件，与标定、评估和部署共用同一装配方式。
    """
    from RLUpdate.src.modeling import build_model_wrapper
    from RLUpdate.src.trained_modules import load_dynamic_backbone_modules

    wrapper = build_model_wrapper(
        model_size,
        num_classes=90,
        pretrain_weights=pretrain_weights,
        device=device,
    )
    load_dynamic_backbone_modules(
        wrapper,
        backbone_modules_pth,
        base_detector_pth=pretrain_weights,
        expected_model_size=model_size,
    )
    return wrapper


def _build_ccm_dataloader(
    *,
    dataset_dir: str,
    image_set: str,
    batch_size: int,
    num_workers: int,
    device: str,
    wrapper,
):
    """在已装配的检测器包装器上构建 COCO 数据加载器。"""
    from rfdetr.datasets import build_dataset
    from rfdetr.util import misc as utils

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
    return loader


def _extract_ccm_features(
    wrapper,
    samples,
    targets: list[dict[str, Any]],
    device: torch.device,
    *,
    complexity_input_source: str,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """提取与 LWDETR 路由接缝一致的 complexity 输入。

    预训练必须复用真实运行时输入格式，否则 CCM 在离线训练得到的表征会与 TierPPO
    或部署时看到的 Encoder 特征发生分布错位：flatten_token 消费最高层特征的
    token 视图，projector_p4 直接消费最高层 P4 特征图。
    """
    model = wrapper.model.model
    model.eval()
    with torch.no_grad():
        features, _ = model.backbone(samples)
        top_feature = features[0].decompose()[0].detach()
        if complexity_input_source == "projector_p4":
            complexity_input = top_feature
            complexity_spatial_shapes = None
        else:
            height, width = int(top_feature.shape[-2]), int(top_feature.shape[-1])
            complexity_input = top_feature.flatten(2).transpose(1, 2)
            complexity_spatial_shapes = torch.tensor([[height, width]], dtype=torch.long)

    complexity_target = compute_image_complexity_from_targets(targets).to(device)
    return complexity_input, complexity_spatial_shapes, complexity_target


def _build_ccm(
    model_size: str,
    device: torch.device,
    *,
    ccm_variant: str = "baseline",
    hidden_channels: int | None = None,
) -> nn.Module:
    """以所选 RF-DETR 的隐藏维度构建 CCM，确保输入通道严格匹配。"""
    from RLUpdate.policy.ccm_factory import build_existing_ccm
    from RLUpdate.src.modeling import get_model_spec

    detector_hidden_dim = int(get_model_spec(model_size).config_cls()().hidden_dim)
    ccm = build_existing_ccm(
        feature_dim=detector_hidden_dim,
        variant=ccm_variant,
        hidden_channels=hidden_channels,
        use_ccm=True,
    )
    if ccm is None:
        raise RuntimeError("CCM pretrain requires use_ccm=True")
    return ccm.to(device)


def _compute_pretrain_losses(
    ccm: nn.Module,
    complexity_input: torch.Tensor,
    complexity_spatial_shapes: torch.Tensor | None,
    targets: list[dict[str, Any]],
    complexity_target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """计算一个批次的 CCM 辅助回归与标量复杂度回归损失。

    对 ES-MoE CCM：forward(targets=None) 仍会在 train 态写入 MoE aux，
    此处把它并入 aux_loss，使负载均衡与 z-loss 参与预训练。
    """
    ccm_output = ccm(complexity_input, spatial_shapes=complexity_spatial_shapes, targets=None)
    embedding = ccm_output.embedding

    if hasattr(ccm, "_compute_aux_targets"):
        aux_targets = ccm._compute_aux_targets(targets)
    else:
        from RLUpdate.src.complexity import compute_ccm_aux_targets

        aux_targets = compute_ccm_aux_targets(targets)

    if aux_targets is None:
        aux_loss = torch.zeros((), device=embedding.device)
    else:
        aux_loss = F.mse_loss(ccm.aux_head(embedding), aux_targets.to(embedding.device))

    # YOLO-Master 风格 mixture aux：只在本步 CCM.forward 内计数一次。
    moe_aux = getattr(getattr(ccm, "moe", None), "aux_loss", None)
    if moe_aux is None:
        breakdown = getattr(ccm, "last_loss_breakdown", None) or {}
        moe_value = breakdown.get("moe_aux")
        if moe_value is not None and ccm.training:
            moe_aux = torch.as_tensor(float(moe_value), device=embedding.device, dtype=embedding.dtype)
    if moe_aux is not None and torch.is_tensor(moe_aux):
        aux_loss = aux_loss + moe_aux

    complexity_pred = ccm.complexity_head(embedding.detach()).squeeze(-1)
    complexity_loss = F.mse_loss(complexity_pred, complexity_target.to(embedding.device))
    return aux_loss, complexity_loss


def _train_ccm_epoch(
    ccm: nn.Module,
    wrapper,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    complexity_input_source: str,
    max_batches: int | None = None,
    reporter: BatchProgressReporter | None = None,
) -> dict[str, float]:
    """训练一个 CCM epoch，同时保持检测器特征提取完全冻结。"""
    ccm.train()
    total_aux_loss = 0.0
    total_complexity_loss = 0.0
    batch_count = 0
    batch_limit = max_batches if max_batches is not None else len(loader)

    for step, (samples, targets) in enumerate(itertools.islice(loader, int(batch_limit)), start=1):
        batch_started_at, data_time = reporter.begin_batch() if reporter else (0.0, 0.0)
        samples = samples.to(device)
        moved_targets = _move_targets_to_device(targets, device)
        complexity_input, complexity_spatial_shapes, complexity_target = _extract_ccm_features(
            wrapper,
            samples,
            moved_targets,
            device,
            complexity_input_source=complexity_input_source,
        )
        aux_loss, complexity_loss = _compute_pretrain_losses(
            ccm,
            complexity_input,
            complexity_spatial_shapes,
            moved_targets,
            complexity_target,
        )
        total_loss = aux_loss + complexity_loss

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(ccm.parameters(), max_norm=1.0)
        optimizer.step()

        if reporter:
            reporter.finish_batch(
                step=step,
                started_at=batch_started_at,
                data_time=data_time,
                losses={"total": total_loss, "aux": aux_loss, "complexity": complexity_loss},
                optimizer={"learning_rate": optimizer.param_groups[0]["lr"], "gradient_norm": gradient_norm},
                extra={"phase": "train"},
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


@torch.no_grad()
def _validate_ccm(
    ccm: nn.Module,
    wrapper,
    loader: DataLoader,
    device: torch.device,
    *,
    complexity_input_source: str,
    max_batches: int,
    reporter: BatchProgressReporter | None = None,
) -> dict[str, float]:
    """在验证子集上评估 CCM 的标量复杂度与辅助目标误差。"""
    ccm.eval()
    total_aux_loss = 0.0
    total_complexity_loss = 0.0
    batch_count = 0

    for step, (samples, targets) in enumerate(itertools.islice(loader, int(max_batches)), start=1):
        batch_started_at, data_time = reporter.begin_batch() if reporter else (0.0, 0.0)
        samples = samples.to(device)
        moved_targets = _move_targets_to_device(targets, device)
        complexity_input, complexity_spatial_shapes, complexity_target = _extract_ccm_features(
            wrapper,
            samples,
            moved_targets,
            device,
            complexity_input_source=complexity_input_source,
        )
        aux_loss, complexity_loss = _compute_pretrain_losses(
            ccm,
            complexity_input,
            complexity_spatial_shapes,
            moved_targets,
            complexity_target,
        )
        total_aux_loss += float(aux_loss.item())
        total_complexity_loss += float(complexity_loss.item())
        batch_count += 1
        if reporter:
            reporter.finish_batch(
                step=step,
                started_at=batch_started_at,
                data_time=data_time,
                losses={"total": aux_loss + complexity_loss, "aux": aux_loss, "complexity": complexity_loss},
                extra={"phase": "validation"},
            )

    count = max(1, batch_count)
    return {
        "aux_loss": total_aux_loss / count,
        "complexity_loss": total_complexity_loss / count,
        "total_loss": (total_aux_loss + total_complexity_loss) / count,
    }


def _checkpoint_payload(
    *,
    ccm: nn.Module,
    config: "TrainConfig",
    epoch: int,
    train_metrics: dict[str, float],
    val_metrics: dict[str, float] | None = None,
) -> dict[str, Any]:
    """补齐严格加载所需的身份字段：类型、版本、CCM 配置与检测器/压缩权重身份。"""
    from pathlib import Path

    from RLUpdate.catalog.provenance import sha256_file
    from RLUpdate.src.trained_modules import CCM_ARTIFACT_TYPE

    tier = config.tier_ppo
    payload: dict[str, Any] = {
        "artifact_type": CCM_ARTIFACT_TYPE,
        "schema_version": 1,
        "complexity_module": ccm.state_dict(),
        "model_size": config.model.size,
        "ccm_variant": str(tier.ccm_variant),
        "ccm_hidden_channels": tier.ccm_hidden_channels,
        "complexity_input_source": str(tier.complexity_input_source),
        "base_detector_sha256": sha256_file(
            Path(config.model.base_detector_pth).expanduser().resolve()
        ),
        "backbone_modules_path": str(
            Path(config.model.backbone_modules_pth).expanduser().resolve()
        ),
        "epoch": int(epoch),
        "train_metrics": train_metrics,
    }
    if val_metrics is not None:
        payload["val_metrics"] = val_metrics
    return payload


def run_ccm_pretrain(config: "TrainConfig") -> dict[str, Any]:
    """执行独立 CCM 预训练并保存可加载 checkpoint。

    此入口故意不生成或修改 ActionCatalog；Catalog 是设备标定产物，CCM 预训练只为
    之后的图像复杂度路由提供初始化。
    """
    if config.model.backbone_modules_pth is None:
        raise ValueError(
            "ccm_pretrain requires model.backbone_modules_pth: the CCM must be "
            "trained on the same compressed Encoder features that TierPPO sees"
        )
    torch.manual_seed(int(config.runtime.seed))
    device = torch.device(config.runtime.device)
    ccm_cfg = config.ccm_pretrain
    output_dir = log_dir(config)

    wrapper = _build_feature_wrapper(
        config.model.size,
        str(device),
        config.model.base_detector_pth,
        config.model.backbone_modules_pth,
    )
    train_loader = _build_ccm_dataloader(
        dataset_dir=str(config.dataset.dir),
        image_set="train",
        batch_size=ccm_cfg.batch_size,
        num_workers=config.runtime.num_workers,
        device=str(device),
        wrapper=wrapper,
    )
    val_loader = _build_ccm_dataloader(
        dataset_dir=str(config.dataset.dir),
        image_set="val",
        batch_size=ccm_cfg.batch_size,
        num_workers=config.runtime.num_workers,
        device=str(device),
        wrapper=wrapper,
    )

    ccm_variant = getattr(config.tier_ppo, "ccm_variant", "baseline")
    ccm = _build_ccm(
        config.model.size,
        device,
        ccm_variant=str(ccm_variant),
        hidden_channels=config.tier_ppo.ccm_hidden_channels,
    )
    optimizer = torch.optim.AdamW(
        ccm.parameters(),
        lr=float(ccm_cfg.learning_rate),
        weight_decay=float(ccm_cfg.weight_decay),
    )

    best_val_loss = float("inf")
    best_checkpoint_path = None
    train_metrics: dict[str, float] = {}
    val_metrics: dict[str, float] | None = None
    complexity_input_source = str(config.tier_ppo.complexity_input_source)

    for epoch in range(1, int(ccm_cfg.epochs) + 1):
        train_steps = int(ccm_cfg.train_batches if ccm_cfg.train_batches is not None else len(train_loader))
        train_reporter = BatchProgressReporter(
            "CCM-train", print_freq=config.runtime.print_freq, device=device
        )
        train_reporter.start_epoch(epoch, int(ccm_cfg.epochs), train_steps)
        train_metrics = _train_ccm_epoch(
            ccm,
            wrapper,
            train_loader,
            optimizer,
            device,
            complexity_input_source=complexity_input_source,
            max_batches=ccm_cfg.train_batches,
            reporter=train_reporter,
        )
        should_validate = epoch % int(ccm_cfg.swap_test_interval) == 0 or epoch == int(ccm_cfg.epochs)
        if should_validate:
            validation_reporter = BatchProgressReporter(
                "CCM-validation", print_freq=config.runtime.print_freq, device=device
            )
            validation_reporter.start_epoch(epoch, int(ccm_cfg.epochs), int(ccm_cfg.val_batches))
            val_metrics = _validate_ccm(
                ccm,
                wrapper,
                val_loader,
                device,
                complexity_input_source=complexity_input_source,
                max_batches=ccm_cfg.val_batches,
                reporter=validation_reporter,
            )
            checkpoint_path = output_dir / f"ccm_epoch_{epoch}.pth"
            save_checkpoint_artifact(
                checkpoint_path,
                config,
                _checkpoint_payload(
                    ccm=ccm,
                    config=config,
                    epoch=epoch,
                    train_metrics=train_metrics,
                    val_metrics=val_metrics,
                ),
            )
            if val_metrics["total_loss"] < best_val_loss:
                best_val_loss = val_metrics["total_loss"]
                best_checkpoint_path = checkpoint_path

        train_reporter.log_summary(
            f"CCM epoch {epoch}/{ccm_cfg.epochs} summary",
            {
                "train total loss": f"{train_metrics['total_loss']:.4f}",
                "train aux loss": f"{train_metrics['aux_loss']:.4f}",
                "train complexity loss": f"{train_metrics['complexity_loss']:.4f}",
                "validation total loss": f"{val_metrics['total_loss']:.4f}" if val_metrics else None,
                "learning rate": f"{optimizer.param_groups[0]['lr']:.3e}",
            },
        )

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
            config=config,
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
