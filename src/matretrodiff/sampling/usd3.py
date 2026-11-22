from __future__ import annotations

from dataclasses import dataclass

import torch

from matretrodiff.data import DiffusionBatch
from matretrodiff.diffusion.usd3 import DiscreteUSD3Scheduler
from matretrodiff.models import MaterialDiffusionBackbone
from matretrodiff.models.diffusion_backbone import EncodedMaterials


@dataclass(frozen=True)
class USD3SamplingConfig:
    num_backward_steps: int | None = None
    cache_precursor_anchor: bool = False
    cache_precursor_embeddings: bool = False


@dataclass
class USD3StaticSamplingCache:
    precursor_material_embedding: torch.Tensor | None = None
    precursor_anchor: torch.Tensor | None = None
    precursor_mask: torch.Tensor | None = None


def denoise_batch_logits(
    model: MaterialDiffusionBackbone,
    batch: DiffusionBatch,
    x_t: torch.Tensor,
    model_time: torch.Tensor,
    cached_target_condition: EncodedMaterials | None = None,
    cached_precursor_material_embedding: torch.Tensor | None = None,
    cached_precursor_anchor: torch.Tensor | None = None,
    cached_precursor_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    material_set = None
    cached_material_set_embedding = None
    if cached_precursor_material_embedding is None:
        material_set = batch.material_set_from_indices(x_t)
    else:
        cached_material_set_embedding = gather_embeddings_by_index(
            cached_precursor_material_embedding,
            x_t,
            validate_indices=False,
        )
    out = model(
        material_set=material_set,
        target=batch.target,
        precursor_batch=batch.precursor_library,
        precursor_mask=batch.precursor_library_mask,
        time_steps=model_time,
        cached_target_condition=cached_target_condition,
        cached_material_set_embedding=cached_material_set_embedding,
        cached_precursor_anchor=cached_precursor_anchor,
        cached_precursor_mask=cached_precursor_mask,
    )
    return out.extendable_scores


def _repeat_material_batch(
    batch,
    repeats: int,
):
    return type(batch)(*(
        tensor.repeat_interleave(repeats, dim=0)
        for tensor in batch
    ))


def _repeat_encoded_materials(
    encoded: EncodedMaterials,
    repeats: int,
) -> EncodedMaterials:
    return EncodedMaterials(
        material_embedding=encoded.material_embedding.repeat_interleave(
            repeats,
            dim=0,
        ),
        element_embedding=encoded.element_embedding.repeat_interleave(
            repeats,
            dim=0,
        ),
        element_mask=encoded.element_mask.repeat_interleave(
            repeats,
            dim=0,
        ),
    )


def _repeat_precursor_library(
    batch,
    batch_size: int,
    repeats: int,
):
    if batch is None:
        return None
    if batch.fracs.dim() >= 3 and batch.fracs.size(0) == batch_size:
        return _repeat_material_batch(batch, repeats)
    return batch


def repeat_diffusion_batch(
    batch: DiffusionBatch,
    repeats: int,
) -> DiffusionBatch:
    repeats = int(repeats)
    if repeats <= 0:
        raise ValueError(f"repeats must be positive, got {repeats}")
    if repeats == 1:
        return batch
    batch_size = int(batch.precursor_indices.size(0))
    target_formulas = tuple(
        formula
        for formula in batch.target_formulas
        for _repeat_idx in range(repeats)
    )
    return DiffusionBatch(
        target=_repeat_material_batch(batch.target, repeats),
        precursor_indices=batch.precursor_indices.repeat_interleave(
            repeats,
            dim=0,
        ),
        row_indices=batch.row_indices.repeat_interleave(repeats, dim=0),
        precursor_library=_repeat_precursor_library(
            batch.precursor_library,
            batch_size,
            repeats,
        ),
        precursor_library_mask=(
            batch.precursor_library_mask.repeat_interleave(repeats, dim=0)
            if batch.precursor_library_mask is not None
            and batch.precursor_library_mask.dim() >= 2
            and batch.precursor_library_mask.size(0) == batch_size
            else batch.precursor_library_mask
        ),
        target_formulas=target_formulas,
        empty_precursor_index=batch.empty_precursor_index,
    )


def gather_embeddings_by_index(
    embedding_table: torch.Tensor,
    indices: torch.Tensor,
    pad_index: int = 0,
    validate_indices: bool = True,
) -> torch.Tensor:
    if embedding_table.dim() != 2:
        raise ValueError(
            "embedding_table must have shape (num_materials, dim), got "
            f"{tuple(embedding_table.shape)}"
        )
    indices = indices.to(device=embedding_table.device, dtype=torch.long)
    gather_indices = torch.where(
        indices == pad_index,
        torch.zeros_like(indices),
        indices,
    )
    if validate_indices:
        if gather_indices.min().item() < 0:
            raise ValueError(f"indices must be >= 0 or pad_index={pad_index}")
        max_index = gather_indices.max().item()
        if max_index >= embedding_table.size(0):
            raw_max_index = indices.max().item()
            raise ValueError(
                f"indices contain material id {raw_max_index}, "
                f"but embedding table size is {embedding_table.size(0)}"
            )
    flat = gather_indices.reshape(-1)
    out_shape = (*indices.shape, embedding_table.size(-1))
    return embedding_table.index_select(0, flat).reshape(out_shape)


def _precompute_precursor_anchor(
    model: MaterialDiffusionBackbone,
    batch: DiffusionBatch,
    static_cache: USD3StaticSamplingCache | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if batch.precursor_library is None:
        return None, None
    if static_cache is not None and static_cache.precursor_anchor is not None:
        return static_cache.precursor_anchor, static_cache.precursor_mask
    material_embedding = _precompute_precursor_material_embedding(
        model,
        batch,
        static_cache=static_cache,
    )
    if material_embedding is None:
        return None, None
    anchor = model.precursor_anchor(material_embedding)
    mask = (
        None
        if batch.precursor_library_mask is None
        else batch.precursor_library_mask.to(
            device=anchor.device,
            dtype=torch.bool,
        )
    )
    if static_cache is not None and batch.precursor_library.fracs.dim() == 2:
        static_cache.precursor_anchor = anchor
        static_cache.precursor_mask = mask
    return anchor, mask


def _precompute_precursor_material_embedding(
    model: MaterialDiffusionBackbone,
    batch: DiffusionBatch,
    static_cache: USD3StaticSamplingCache | None = None,
) -> torch.Tensor | None:
    if batch.precursor_library is None:
        return None
    if (
        static_cache is not None
        and static_cache.precursor_material_embedding is not None
    ):
        return static_cache.precursor_material_embedding
    encoded = model.encode_materials(batch.precursor_library)
    material_embedding = encoded.material_embedding
    if static_cache is not None and batch.precursor_library.fracs.dim() == 2:
        static_cache.precursor_material_embedding = material_embedding
    return material_embedding


@torch.inference_mode()
def sample_usd3_batch(
    model: MaterialDiffusionBackbone,
    batch: DiffusionBatch,
    scheduler: DiscreteUSD3Scheduler,
    marginal: torch.Tensor,
    config: USD3SamplingConfig,
    device: torch.device,
    static_cache: USD3StaticSamplingCache | None = None,
    cached_target_condition: EncodedMaterials | None = None,
) -> torch.Tensor:
    model.eval()
    batch = batch.to(device)
    if cached_target_condition is None:
        cached_target_condition = model.encode_target_condition(batch.target)
    cached_precursor_material_embedding = None
    cached_precursor_anchor = None
    cached_precursor_mask = None
    if config.cache_precursor_embeddings:
        cached_precursor_material_embedding = (
            _precompute_precursor_material_embedding(
                model,
                batch,
                static_cache=static_cache,
            )
        )
    if config.cache_precursor_anchor:
        cached_precursor_anchor, cached_precursor_mask = (
            _precompute_precursor_anchor(
                model,
                batch,
                static_cache=static_cache,
            )
        )

    def denoising_fn(
        x_t: torch.Tensor,
        model_time: torch.Tensor,
    ) -> torch.Tensor:
        return denoise_batch_logits(
            model=model,
            batch=batch,
            x_t=x_t,
            model_time=model_time,
            cached_target_condition=cached_target_condition,
            cached_precursor_material_embedding=(
                cached_precursor_material_embedding
            ),
            cached_precursor_anchor=cached_precursor_anchor,
            cached_precursor_mask=cached_precursor_mask,
        )

    return scheduler.sample(
        denoising_fn=denoising_fn,
        sample_shape=batch.precursor_indices.shape,
        marginal=marginal,
        num_backward_steps=config.num_backward_steps,
        device=device,
    )


@torch.inference_mode()
def sample_usd3_batch_repeated(
    model: MaterialDiffusionBackbone,
    batch: DiffusionBatch,
    scheduler: DiscreteUSD3Scheduler,
    marginal: torch.Tensor,
    config: USD3SamplingConfig,
    device: torch.device,
    num_samples: int,
    static_cache: USD3StaticSamplingCache | None = None,
) -> torch.Tensor:
    num_samples = int(num_samples)
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    batch_size = int(batch.precursor_indices.size(0))
    model.eval()
    batch_device = batch.to(device)
    cached_target_condition = _repeat_encoded_materials(
        model.encode_target_condition(batch_device.target),
        num_samples,
    )
    repeated = repeat_diffusion_batch(batch, num_samples)
    pred = sample_usd3_batch(
        model=model,
        batch=repeated,
        scheduler=scheduler,
        marginal=marginal,
        config=config,
        device=device,
        static_cache=static_cache,
        cached_target_condition=cached_target_condition,
    )
    return pred.reshape(batch_size, num_samples, *pred.shape[1:])
