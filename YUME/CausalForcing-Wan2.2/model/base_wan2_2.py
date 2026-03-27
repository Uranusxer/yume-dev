"""
Wan2.2 5B TI2V base model classes.
Override _initialize_models() to use Wan2.2 wrappers.
All loss computation logic is inherited from the Wan2.1 base classes.
"""

from typing import Tuple
from torch import nn
import torch

from pipeline import SelfForcingTrainingPipeline, TeacherForcingTrainingPipeline, BidirectionalTrainingPipeline
from utils.loss import get_denoising_loss
from utils.wan2_2_wrapper import Wan22DiffusionWrapper, Wan22VAEWrapper, Wan22TextEncoder

# Wan2.2 5B TI2V model constants
WAN22_NUM_HEADS = 24
WAN22_HEAD_DIM = 128
WAN22_NUM_LAYERS = 30
WAN22_PATCH_SIZE = (1, 2, 2)
WAN22_VAE_STRIDE = (4, 16, 16)


def compute_frame_seq_length(H, W, vae_stride=WAN22_VAE_STRIDE, patch_size=WAN22_PATCH_SIZE):
    """Compute frame_seq_length from pixel resolution.
    H, W are the latent spatial dims (after VAE, before patch embed)."""
    return (H // patch_size[1]) * (W // patch_size[2])


class BaseModel22(nn.Module):
    def __init__(self, args, device):
        super().__init__()
        self._initialize_models(args, device)

        self.device = device
        self.args = args
        self.dtype = torch.bfloat16 if args.mixed_precision else torch.float32
        if hasattr(args, "denoising_step_list"):
            self.denoising_step_list = torch.tensor(args.denoising_step_list, dtype=torch.long, device=self.device)
            if args.warp_denoising_step:
                timesteps = torch.cat((self.scheduler.timesteps.cpu(), torch.tensor([0], dtype=torch.float32))).to(self.device)
                self.denoising_step_list = timesteps[1000 - self.denoising_step_list]

        # Compute frame_seq_length from config
        shape = getattr(args, "image_or_video_shape", [1, 31, 48, 22, 40])
        self.frame_seq_length = compute_frame_seq_length(shape[3], shape[4])
        self.num_heads = WAN22_NUM_HEADS
        self.head_dim = WAN22_HEAD_DIM
        self.num_transformer_blocks = WAN22_NUM_LAYERS

    def _initialize_models(self, args, device):
        checkpoint_path = getattr(args, "model_kwargs", {}).get(
            "model_name", "/cephfs/shared/models/models--Wan-AI--Wan2.2-TI2V-5B")

        self.real_model_name = getattr(args, "real_name", checkpoint_path)
        self.fake_model_name = getattr(args, "fake_name", checkpoint_path)
        self.iscausal = getattr(args, "causal", True)

        self.generator = Wan22DiffusionWrapper(**getattr(args, "model_kwargs", {}), is_causal=self.iscausal)
        self.generator.model.requires_grad_(True)

        self.real_score = Wan22DiffusionWrapper(model_name=self.real_model_name, is_causal=False)
        self.real_score.model.requires_grad_(False)

        self.fake_score = Wan22DiffusionWrapper(model_name=self.fake_model_name, is_causal=False)
        self.fake_score.model.requires_grad_(True)

        self.text_encoder = Wan22TextEncoder(checkpoint_path=checkpoint_path)
        self.text_encoder.requires_grad_(False)

        self.vae = Wan22VAEWrapper(checkpoint_path=checkpoint_path)
        self.vae.requires_grad_(False)

        self.scheduler = self.generator.get_scheduler()
        self.scheduler.timesteps = self.scheduler.timesteps.to(device)

    def _get_timestep(
            self,
            min_timestep, max_timestep, batch_size, num_frame,
            num_frame_per_block, uniform_timestep=False
    ):
        """Same logic as Wan2.1 BaseModel._get_timestep()"""
        if uniform_timestep:
            timestep = torch.randint(min_timestep, max_timestep, [batch_size, 1],
                                     device=self.device, dtype=torch.long).repeat(1, num_frame)
            return timestep
        else:
            timestep = torch.randint(min_timestep, max_timestep, [batch_size, num_frame],
                                     device=self.device, dtype=torch.long)
            if self.independent_first_frame:
                timestep_from_second = timestep[:, 1:]
                timestep_from_second = timestep_from_second.reshape(
                    timestep_from_second.shape[0], -1, num_frame_per_block)
                timestep_from_second[:, :, 1:] = timestep_from_second[:, :, 0:1]
                timestep_from_second = timestep_from_second.reshape(
                    timestep_from_second.shape[0], -1)
                timestep = torch.cat([timestep[:, 0:1], timestep_from_second], dim=1)
            else:
                timestep = timestep.reshape(timestep.shape[0], -1, num_frame_per_block)
                timestep[:, :, 1:] = timestep[:, :, 0:1]
                timestep = timestep.reshape(timestep.shape[0], -1)
            return timestep


class SelfForcingModel22(BaseModel22):
    def __init__(self, args, device):
        super().__init__(args, device)
        self.denoising_loss_func = get_denoising_loss(args.denoising_loss_type)()
        self.inference_pipeline = None

    def _get_pipeline_kwargs(self):
        """Return extra kwargs for pipeline initialization with Wan2.2 params."""
        return dict(
            frame_seq_length=self.frame_seq_length,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            num_transformer_blocks=self.num_transformer_blocks,
        )

    def _run_generator(self, image_or_video_shape, conditional_dict, clean_latent=None, initial_latent=None):
        from einops import rearrange
        import torch.distributed as dist

        assert getattr(self.args, "backward_simulation", True)
        if initial_latent is not None:
            conditional_dict["initial_latent"] = initial_latent
        if self.args.i2v:
            noise_shape = [image_or_video_shape[0], image_or_video_shape[1] - 1, *image_or_video_shape[2:]]
        else:
            noise_shape = image_or_video_shape.copy()

        min_num_frames = 20 if self.args.independent_first_frame else 21
        max_num_frames = self.num_training_frames - 1 if self.args.independent_first_frame else self.num_training_frames
        assert max_num_frames % self.num_frame_per_block == 0
        assert min_num_frames % self.num_frame_per_block == 0
        max_num_blocks = max_num_frames // self.num_frame_per_block
        min_num_blocks = min_num_frames // self.num_frame_per_block
        num_generated_blocks = torch.randint(min_num_blocks, max_num_blocks + 1, (1,), device=self.device)
        dist.broadcast(num_generated_blocks, src=0)
        num_generated_blocks = num_generated_blocks.item()
        num_generated_frames = num_generated_blocks * self.num_frame_per_block
        if self.args.independent_first_frame and initial_latent is None:
            num_generated_frames += 1
            min_num_frames += 1
        noise_shape[1] = num_generated_frames

        clean_image_or_video = None
        if clean_latent:
            clean_image_or_video = clean_latent.to(self.dtype).to(self.device)
            assert clean_image_or_video.shape == tuple(noise_shape)

        pred_image_or_video, denoised_timestep_from, denoised_timestep_to = self._consistency_backward_simulation(
            noise=torch.randn(noise_shape, device=self.device, dtype=self.dtype),
            clean_image_or_video=clean_image_or_video,
            **conditional_dict,
        )

        num_train_frames = getattr(self.args, "num_train_frames", 21)
        if pred_image_or_video.shape[1] > num_train_frames:
            with torch.no_grad():
                latent_to_decode = pred_image_or_video[:, :-(num_train_frames - 1), ...]
                pixels = self.vae.decode_to_pixel(latent_to_decode)
                frame = pixels[:, -1:, ...].to(self.dtype)
                frame = rearrange(frame, "b t c h w -> b c t h w")
                image_latent = self.vae.encode_to_latent(frame).to(self.dtype)
            pred_image_or_video_last = torch.cat([image_latent, pred_image_or_video[:, -(num_train_frames - 1):, ...]], dim=1)
        else:
            pred_image_or_video_last = pred_image_or_video

        if num_generated_frames != min_num_frames:
            gradient_mask = torch.ones_like(pred_image_or_video_last, dtype=torch.bool)
            if self.args.independent_first_frame:
                gradient_mask[:, :1] = False
            else:
                gradient_mask[:, :self.num_frame_per_block] = False
        else:
            gradient_mask = None

        pred_image_or_video_last = pred_image_or_video_last.to(self.dtype)
        return pred_image_or_video_last, gradient_mask, denoised_timestep_from, denoised_timestep_to

    def _consistency_backward_simulation(self, noise, clean_image_or_video=None, **conditional_dict):
        if self.inference_pipeline is None:
            self._initialize_inference_pipeline()
        return self.inference_pipeline.inference_with_trajectory(
            noise=noise, clean_image_or_video=clean_image_or_video, **conditional_dict)

    def _initialize_inference_pipeline(self):
        self.inference_pipeline = SelfForcingTrainingPipeline(
            denoising_step_list=self.denoising_step_list,
            scheduler=self.scheduler,
            generator=self.generator,
            num_frame_per_block=self.num_frame_per_block,
            independent_first_frame=self.args.independent_first_frame,
            same_step_across_blocks=self.args.same_step_across_blocks,
            last_step_only=self.args.last_step_only,
            num_max_frames=self.num_training_frames,
            context_noise=self.args.context_noise,
            **self._get_pipeline_kwargs()
        )


class TeacherForcingModel22(BaseModel22):
    def __init__(self, args, device):
        super().__init__(args, device)
        self.denoising_loss_func = get_denoising_loss(args.denoising_loss_type)()
        self.inference_pipeline = None

    def _get_pipeline_kwargs(self):
        return dict(
            frame_seq_length=self.frame_seq_length,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            num_transformer_blocks=self.num_transformer_blocks,
        )

    def _run_generator(self, image_or_video_shape, conditional_dict, clean_latent=None, initial_latent=None):
        from einops import rearrange
        import torch.distributed as dist

        assert getattr(self.args, "backward_simulation", True)
        if initial_latent is not None:
            conditional_dict["initial_latent"] = initial_latent
        noise_shape = image_or_video_shape.copy()

        min_num_frames = 20 if self.args.independent_first_frame else 21
        max_num_frames = self.num_training_frames - 1 if self.args.independent_first_frame else self.num_training_frames
        assert max_num_frames % self.num_frame_per_block == 0
        assert min_num_frames % self.num_frame_per_block == 0
        max_num_blocks = max_num_frames // self.num_frame_per_block
        min_num_blocks = min_num_frames // self.num_frame_per_block
        num_generated_blocks = torch.randint(min_num_blocks, max_num_blocks + 1, (1,), device=self.device)
        dist.broadcast(num_generated_blocks, src=0)
        num_generated_blocks = num_generated_blocks.item()
        num_generated_frames = num_generated_blocks * self.num_frame_per_block
        if self.args.independent_first_frame and initial_latent is None:
            num_generated_frames += 1
            min_num_frames += 1
        noise_shape[1] = num_generated_frames

        clean_image_or_video = clean_latent.to(self.dtype).to(self.device)
        assert clean_image_or_video.shape == tuple(noise_shape)

        pred_image_or_video, denoised_timestep_from, denoised_timestep_to = self._consistency_backward_simulation_tf(
            noise=torch.randn(noise_shape, device=self.device, dtype=self.dtype),
            clean_image_or_video=clean_image_or_video,
            **conditional_dict,
        )

        num_train_frames = getattr(self.args, "num_train_frames", 21)
        if pred_image_or_video.shape[1] > num_train_frames:
            with torch.no_grad():
                latent_to_decode = pred_image_or_video[:, :-(num_train_frames - 1), ...]
                pixels = self.vae.decode_to_pixel(latent_to_decode)
                frame = pixels[:, -1:, ...].to(self.dtype)
                frame = rearrange(frame, "b t c h w -> b c t h w")
                image_latent = self.vae.encode_to_latent(frame).to(self.dtype)
            pred_image_or_video_last = torch.cat([image_latent, pred_image_or_video[:, -(num_train_frames - 1):, ...]], dim=1)
        else:
            pred_image_or_video_last = pred_image_or_video

        if num_generated_frames != min_num_frames:
            gradient_mask = torch.ones_like(pred_image_or_video_last, dtype=torch.bool)
            if self.args.independent_first_frame:
                gradient_mask[:, :1] = False
            else:
                gradient_mask[:, :self.num_frame_per_block] = False
        else:
            gradient_mask = None

        pred_image_or_video_last = pred_image_or_video_last.to(self.dtype)
        return pred_image_or_video_last, gradient_mask, denoised_timestep_from, denoised_timestep_to

    def _consistency_backward_simulation_tf(self, noise, clean_image_or_video, **conditional_dict):
        if self.inference_pipeline is None:
            self._initialize_inference_pipeline_tf()
        return self.inference_pipeline.inference_with_trajectory(
            noise=noise, clean_image_or_video=clean_image_or_video, **conditional_dict)

    def _initialize_inference_pipeline_tf(self):
        self.inference_pipeline = TeacherForcingTrainingPipeline(
            denoising_step_list=self.denoising_step_list,
            scheduler=self.scheduler,
            generator=self.generator,
            num_frame_per_block=self.num_frame_per_block,
            independent_first_frame=self.args.independent_first_frame,
            same_step_across_blocks=self.args.same_step_across_blocks,
            last_step_only=self.args.last_step_only,
            num_max_frames=self.num_training_frames,
            context_noise=self.args.context_noise,
            spatial_self=True,
            **self._get_pipeline_kwargs()
        )


class BidirectionalModel22(BaseModel22):
    def __init__(self, args, device):
        super().__init__(args, device)
        self.denoising_loss_func = get_denoising_loss(args.denoising_loss_type)()
        self.inference_pipeline = None

    def _get_pipeline_kwargs(self):
        return dict(
            frame_seq_length=self.frame_seq_length,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            num_transformer_blocks=self.num_transformer_blocks,
        )

    def _run_generator(self, image_or_video_shape, conditional_dict, clean_latent=None, initial_latent=None):
        from einops import rearrange
        import torch.distributed as dist

        assert getattr(self.args, "backward_simulation", True)
        if initial_latent is not None:
            conditional_dict["initial_latent"] = initial_latent
        noise_shape = image_or_video_shape.copy()

        min_num_frames = 20 if self.args.independent_first_frame else 21
        max_num_frames = self.num_training_frames - 1 if self.args.independent_first_frame else self.num_training_frames
        assert max_num_frames % self.num_frame_per_block == 0
        assert min_num_frames % self.num_frame_per_block == 0
        max_num_blocks = max_num_frames // self.num_frame_per_block
        min_num_blocks = min_num_frames // self.num_frame_per_block
        num_generated_blocks = torch.randint(min_num_blocks, max_num_blocks + 1, (1,), device=self.device)
        dist.broadcast(num_generated_blocks, src=0)
        num_generated_blocks = num_generated_blocks.item()
        num_generated_frames = num_generated_blocks * self.num_frame_per_block
        if self.args.independent_first_frame and initial_latent is None:
            num_generated_frames += 1
            min_num_frames += 1
        noise_shape[1] = num_generated_frames

        pred_image_or_video, denoised_timestep_from, denoised_timestep_to = self._consistency_backward_simulation_bidirectional(
            noise=torch.randn(noise_shape, device=self.device, dtype=self.dtype),
            **conditional_dict,
        )

        num_train_frames = getattr(self.args, "num_train_frames", 21)
        if pred_image_or_video.shape[1] > num_train_frames:
            with torch.no_grad():
                latent_to_decode = pred_image_or_video[:, :-(num_train_frames - 1), ...]
                pixels = self.vae.decode_to_pixel(latent_to_decode)
                frame = pixels[:, -1:, ...].to(self.dtype)
                frame = rearrange(frame, "b t c h w -> b c t h w")
                image_latent = self.vae.encode_to_latent(frame).to(self.dtype)
            pred_image_or_video_last = torch.cat([image_latent, pred_image_or_video[:, -(num_train_frames - 1):, ...]], dim=1)
        else:
            pred_image_or_video_last = pred_image_or_video

        if num_generated_frames != min_num_frames:
            gradient_mask = torch.ones_like(pred_image_or_video_last, dtype=torch.bool)
            if self.args.independent_first_frame:
                gradient_mask[:, :1] = False
            else:
                gradient_mask[:, :self.num_frame_per_block] = False
        else:
            gradient_mask = None

        pred_image_or_video_last = pred_image_or_video_last.to(self.dtype)
        return pred_image_or_video_last, gradient_mask, denoised_timestep_from, denoised_timestep_to

    def _consistency_backward_simulation_bidirectional(self, noise, **conditional_dict):
        if self.inference_pipeline is None:
            self._initialize_inference_pipeline_bidirectional()
        return self.inference_pipeline.inference_with_trajectory(noise=noise, **conditional_dict)

    def _initialize_inference_pipeline_bidirectional(self):
        self.inference_pipeline = BidirectionalTrainingPipeline(
            denoising_step_list=self.denoising_step_list,
            scheduler=self.scheduler,
            generator=self.generator,
            num_frame_per_block=self.num_frame_per_block,
            independent_first_frame=self.args.independent_first_frame,
            same_step_across_blocks=self.args.same_step_across_blocks,
            last_step_only=self.args.last_step_only,
            num_max_frames=self.num_training_frames,
            context_noise=self.args.context_noise,
            spatial_self=True,
            **self._get_pipeline_kwargs()
        )
