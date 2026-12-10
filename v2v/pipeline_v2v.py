import functools
import inspect

import torch

from model_MyWanPipeline import (
    MyWanVideoPipeline,
    MyWanVideoUnit_InputVideoEmbedder,
    WanVideoUnit_MyControlTrack,
    WanVideoUnit_MyControlVAE,
)


class MyWanVideoUnit_InputVideoEmbedder_V2V(MyWanVideoUnit_InputVideoEmbedder):
    def process(self, pipe: MyWanVideoPipeline, input_video, noise, tiled, tile_size, tile_stride):
        if input_video is None:
            return {"latents": noise}
        pipe.load_models_to_device(["vae"])
        vae_dtype = next(pipe.vae.parameters()).dtype
        with torch.no_grad():
            video = pipe.preprocess_video(input_video).to(dtype=vae_dtype, device=pipe.device)
            input_latents = pipe.vae.encode(
                video, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride,
            ).to(dtype=pipe.torch_dtype, device=pipe.device)
        pipe.load_models_to_device([])
        if pipe.scheduler.training:
            return {"latents": noise, "input_latents": input_latents}
        return {"latents": pipe.scheduler.add_noise(
            input_latents, noise, timestep=pipe.scheduler.timesteps[0])}


class WanVideoUnit_MyControlVAE_V2V(WanVideoUnit_MyControlVAE):
    def process(self, pipe: MyWanVideoPipeline, reference, tiled, tile_size, tile_stride):
        if reference is None:
            return {"reference_latents": None}

        pipe.load_models_to_device(self.onload_model_names)
        assert reference.ndim == 4 and reference.shape[1] == 3, str(reference.shape)
        num_ref = reference.shape[0]
        assert num_ref % 4 == 1, (
            f"reference frame count must be 1 (mod 4), got {num_ref}"
        )

        vae_dtype = next(pipe.vae.parameters()).dtype
        clip = reference.permute(1, 0, 2, 3).unsqueeze(0)
        with torch.no_grad():
            reference_latents = pipe.vae.encode(
                clip.to(dtype=vae_dtype, device=pipe.device),
                device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride,
            ).to(dtype=pipe.torch_dtype, device=pipe.device)

        pipe.load_models_to_device([])
        assert reference_latents.shape[2] == 1 + (num_ref - 1) // 4, str(reference_latents.shape)
        assert reference_latents.shape[-2:] == (
            reference.shape[-2] // pipe.vae.upsampling_factor,
            reference.shape[-1] // pipe.vae.upsampling_factor,
        )
        return {"reference_latents": reference_latents}


class WanVideoUnit_MyControlTrack_V2V(WanVideoUnit_MyControlTrack):
    def process(
        self, pipe: MyWanVideoPipeline,
        uvz_video, uvz_reference, uv_video_long, uv_reference_long,
        vis_video, vis_reference, instance_id, reference_latents,
        num_frames, height, width,
        use_gradient_checkpointing=False,
        use_gradient_checkpointing_offload=False,
        use_gradient_checkpointing_adapter_only=False,
    ):
        assert torch.is_floating_point(uvz_video)
        assert num_frames % 4 == 1
        if uvz_reference is not None:
            assert uvz_video.ndim == 3 and uvz_reference.ndim == 3
            assert vis_video.ndim == 2 and vis_reference.ndim == 2
            num_ref = uvz_reference.shape[0]
            assert num_ref % 4 == 1, f"reference frame count must be 1 (mod 4), got {num_ref}"
            assert reference_latents is None or reference_latents.shape[2] == 1 + (num_ref - 1) // 4

        adapter_requires_grad = getattr(pipe, "adapter_requires_grad", True)
        ckpt = adapter_requires_grad and (
            use_gradient_checkpointing or use_gradient_checkpointing_adapter_only)

        def compute_condition(adapter_model, instance_id2):
            video_track_condition, precomputed_track_id_embedding = adapter_model(
                uv=uv_video_long, vis=vis_video, disp=uvz_video[..., 2],
                instance_id=instance_id2, F=num_frames, H=height, W=width,
                use_gradient_checkpointing=ckpt,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            )
            assert video_track_condition.shape == (
                1, 1, 1 + (num_frames - 1) // 4, pipe.adapter_dit_hidden_dim,
                height // pipe.vae.upsampling_factor // 2,
                width // pipe.vae.upsampling_factor // 2,
            )

            if uvz_reference is None:
                return video_track_condition, None

            if not adapter_requires_grad:
                torch.cuda.empty_cache()

            reference_track_condition, _ = adapter_model(
                uv=uv_reference_long, vis=vis_reference, disp=uvz_reference[..., 2],
                instance_id=instance_id2, F=uvz_reference.shape[0], H=height, W=width,
                use_gradient_checkpointing=ckpt,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                precomputed_track_id_embedding=precomputed_track_id_embedding,
            )
            assert reference_track_condition.shape == (
                1, 1, 1 + (uvz_reference.shape[0] - 1) // 4, pipe.adapter_dit_hidden_dim,
                height // pipe.vae.upsampling_factor // 2,
                width // pipe.vae.upsampling_factor // 2,
            )
            return video_track_condition, reference_track_condition

        grad_ctx = torch.enable_grad if adapter_requires_grad else torch.no_grad

        pipe.load_models_to_device(("my_adapter",))
        instance_id = instance_id.to(device=pipe.device)
        with grad_ctx():
            vid_cond, ref_cond = compute_condition(pipe.my_adapter, instance_id)
        res = {"video_track_condition": vid_cond, "reference_track_condition": ref_cond}
        pipe.load_models_to_device([])

        if getattr(pipe, "my_adapter2", None) is not None:
            pipe.load_models_to_device(("my_adapter2",))
            with grad_ctx():
                vid_cond2, ref_cond2 = compute_condition(pipe.my_adapter2, instance_id)
            res["video_track_condition_2"] = vid_cond2
            res["reference_track_condition_2"] = ref_cond2
            pipe.load_models_to_device([])

        return res


def patch_pipeline_for_v2v(pipe: MyWanVideoPipeline) -> MyWanVideoPipeline:
    pipe.adapter_requires_grad = False
    replaced = {WanVideoUnit_MyControlVAE: WanVideoUnit_MyControlVAE_V2V,
                WanVideoUnit_MyControlTrack: WanVideoUnit_MyControlTrack_V2V,
                MyWanVideoUnit_InputVideoEmbedder: MyWanVideoUnit_InputVideoEmbedder_V2V}
    units, count = [], 0
    for unit in pipe.units:
        new_class = replaced.get(type(unit))
        if new_class is None:
            units.append(unit)
        else:
            units.append(new_class())
            count += 1
    assert count == 3, f"expected to replace 3 units, replaced {count}"
    pipe.units = units
    return pipe


def keep_resident_models():
    original = MyWanVideoPipeline.load_models_to_device
    if getattr(original, "keeps_resident", False):
        return

    def load_models_to_device(self, model_names=[]):
        if not getattr(self, "cpu_offload", True):
            device = torch.device(torch.cuda.current_device()) if torch.cuda.is_available() else "cpu"
            for name, model in self.named_children():
                if name in model_names:
                    model.to(device)
            return
        return original(self, model_names)

    load_models_to_device.keeps_resident = True
    MyWanVideoPipeline.load_models_to_device = load_models_to_device


def make_resident(model, device):
    model.to(device=device)
    for module in model.modules():
        if all(hasattr(module, name) for name in ("state", "computation_device", "offload_device", "onload_device")):
            module.state = 2
            module.vram_limit = None
            module.onload_device = device
            module.offload_device = device
    assert all(value.device.type == "cuda" for value in model.parameters())


def allow_empty_tracks(pipe):
    for name in ("my_adapter", "my_adapter2"):
        adapter = getattr(pipe, name, None)
        if adapter is None or getattr(adapter.forward, "allows_empty", False):
            continue
        original = adapter.forward
        signature = inspect.signature(original)

        def forward(*args, original=original, signature=signature, adapter=adapter, **kwargs):
            uv = kwargs.get("uv", args[0] if args else None)
            if uv is None or uv.ndim != 3 or uv.shape[1] != 0:
                return original(*args, **kwargs)
            bound = signature.bind(*args, **kwargs)
            if bound.arguments.get("precomputed_track_id_embedding") is None:
                parameter = next(adapter.parameters())
                bound.arguments["precomputed_track_id_embedding"] = parameter.new_empty((0, adapter.track_id_embed_dim))
            return original(*bound.args, **bound.kwargs)

        forward = functools.wraps(original)(forward)
        forward.allows_empty = True
        adapter.forward = forward
    return pipe
