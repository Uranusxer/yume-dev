import argparse
import os
from omegaconf import OmegaConf
import wandb

from trainer import DiffusionTrainer, ODETrainer, ScoreDistillationTrainer, ConsistencyDistillationTrainer, SFTTrainer


def _patch_model_class_for_wan22(config):
    """When model_version=='wan2.2', monkey-patch trainer modules to use Wan2.2 model classes."""
    model_version = getattr(config, "model_version", None)
    if model_version != "wan2.2":
        return

    from model.diffusion_wan2_2 import CausalDiffusion22
    from model.ode_regression_wan2_2 import ODERegression22
    from model.naive_consistency_wan2_2 import NaiveConsistency22
    from model.dmd_wan2_2 import DMD22

    # Patch the trainer modules so they pick up the Wan2.2 classes
    import trainer.diffusion as _td
    import trainer.ode as _to
    import trainer.distillation as _ts
    import trainer.naive_cd as _tn
    import model as _m

    _m.CausalDiffusion = CausalDiffusion22
    _m.ODERegression = ODERegression22
    _m.NaiveConsistency = NaiveConsistency22
    _m.DMD = DMD22

    _td.CausalDiffusion = CausalDiffusion22
    _to.ODERegression = ODERegression22
    _ts.DMD = DMD22
    _tn.NaiveConsistency = NaiveConsistency22


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--no_save", action="store_true")
    parser.add_argument("--no_visualize", action="store_true")
    parser.add_argument("--logdir", type=str, default="", help="Path to the directory to save logs")
    parser.add_argument("--wandb-save-dir", type=str, default="", help="Path to the directory to save wandb logs")
    parser.add_argument("--disable-wandb", action="store_true")
    parser.add_argument("--tf", action="store_true")

    args = parser.parse_args()

    config = OmegaConf.load(args.config_path)
    default_config = OmegaConf.load("configs/default_config.yaml")
    config = OmegaConf.merge(default_config, config)
    config.no_save = args.no_save
    config.no_visualize = args.no_visualize
    config.tf = args.tf
    # get the filename of config_path
    config_name = os.path.basename(args.config_path).split(".")[0]
    config.config_name = config_name
    config.logdir = args.logdir
    config.wandb_save_dir = args.wandb_save_dir
    config.disable_wandb = args.disable_wandb

    # Route to Wan2.2 model classes if model_version is set
    _patch_model_class_for_wan22(config)

    if config.trainer == "diffusion":
        trainer = DiffusionTrainer(config)
    elif config.trainer == "ode":
        trainer = ODETrainer(config)
    elif config.trainer == "score_distillation":
        trainer = ScoreDistillationTrainer(config)
    elif config.trainer == "consistency_distillation":
        trainer = ConsistencyDistillationTrainer(config)
    elif config.trainer == "sft":
        trainer = SFTTrainer(config)
    else:
        raise ValueError(f"Unknown trainer: {config.trainer}")
    trainer.train()

    wandb.finish()


if __name__ == "__main__":
    main()
