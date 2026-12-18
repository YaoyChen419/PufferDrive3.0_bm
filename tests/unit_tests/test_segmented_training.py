"""Exercise short CPU segments through the real Drive training entry point."""

import math
import shutil

import pytest
import torch

from opengigaflow import APIUsageError, rl


@pytest.fixture
def training_config():
    def configure(run_dir, **overrides):
        settings = {
            "run_name": run_dir.name,
            "train.data_dir": str(run_dir),
            "train.device": "cpu",
            "train.precision": "float32",
            "train.rollout_dtype": "float32",
            "train.compile": "false",
            "train.total_timesteps": 10000,
            "train.stop_after_epochs": 2,
            "train.bptt_horizon": 4,
            "train.minibatch_size": 16,
            "train.max_minibatch_size": 16,
            "train.update_epochs": 1,
            "train.anneal_lr": "true",
            "vec.backend": "Serial",
            "vec.num_envs": 1,
            "env.map_dir": "opengigaflow/resources/carla",
            "env.num_maps": 1,
            "env.allow_map_subset": "true",
            "env.num_agents": 4,
            "env.min_agents_per_env": 4,
            "env.max_agents_per_env": 4,
            "policy.fused_slot_encoder": "false",
            "policy.backbone_hidden_size": 32,
            "policy.actor_hidden_size": 16,
            "policy.critic_hidden_size": 16,
        }
        return rl.load_config(rl.ENV_NAME, [f"{key}={value}" for key, value in (settings | overrides).items()])

    return configure


def load_state(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def assert_exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("resume_mode", ["automatic", "explicit", "paired_weights", "standalone_weights"])
def test_ppo_segmented_training(tmp_path, monkeypatch, training_config, resume_mode):
    run_dir = tmp_path / "ppo"
    args = training_config(run_dir)
    rl.train(rl.ENV_NAME, args)
    state_path = run_dir / "trainer_state.pt"
    final_path = run_dir / "final_model.pt"
    first = load_state(state_path)
    assert (first["epoch"], first["global_step"]) == (2, 32)
    assert_exact(load_state(run_dir / "models" / first["model_name"]), first["policy_state_dict"])
    assert_exact(load_state(final_path), first["policy_state_dict"])
    assert (run_dir / "config.yaml").is_file()
    scheduler = first["scheduler_state_dict"]
    assert scheduler["last_epoch"] == 2
    assert scheduler["T_max"] == 625
    first_lr = first["optimizer_state_dict"]["param_groups"][0]["lr"]
    base_lr = args["train"]["learning_rate"]
    assert first_lr == pytest.approx(base_lr * (1 + math.cos(2 * math.pi / 625)) / 2)

    args = training_config(run_dir)
    if resume_mode == "explicit":
        args["train"]["resume_state_path"] = str(state_path)
    if resume_mode == "paired_weights":
        args["load_model_path"] = str(final_path)
    if resume_mode == "standalone_weights":
        weights = tmp_path / "standalone" / "final_model.pt"
        weights.parent.mkdir()
        shutil.copyfile(final_path, weights)
        run_dir = tmp_path / "new_ppo"
        args = training_config(run_dir, load_model_path=str(weights))

    initial_positions = []
    evaluate = rl.PPOTrainer.evaluate

    def observe(trainer):
        if not initial_positions:
            if resume_mode == "standalone_weights":
                assert_exact(trainer.uncompiled_policy.state_dict(), first["policy_state_dict"])
                assert not trainer.optimizer.state
                assert trainer.scheduler.last_epoch == 0
            else:
                assert_exact(trainer.optimizer.state_dict(), first["optimizer_state_dict"])
                assert_exact(trainer.scheduler.state_dict(), scheduler)
                assert_exact(trainer.uncompiled_policy.state_dict(), first["policy_state_dict"])
                assert (trainer.best_score, trainer.ema_max) == (first["best_score"], first["ema_max"])
                rng = rl.capture_rng_state()
                assert rng["python"] == first["rng_state"]["python"]
                assert rng["numpy"][0] == first["rng_state"]["numpy"][0]
                assert (rng["numpy"][1] == first["rng_state"]["numpy"][1]).all()
                assert rng["numpy"][2:] == first["rng_state"]["numpy"][2:]
                assert_exact(rng["torch"], first["rng_state"]["torch"])
            initial_positions.append((trainer.epoch, trainer.global_step, trainer.optimizer.param_groups[0]["lr"]))
        return evaluate(trainer)

    monkeypatch.setattr(rl.PPOTrainer, "evaluate", observe)
    rl.train(rl.ENV_NAME, args)
    second = load_state(run_dir / "trainer_state.pt")
    if resume_mode == "standalone_weights":
        assert initial_positions == [(0, 0, base_lr)]
        assert (second["epoch"], second["global_step"]) == (2, 32)
    else:
        assert initial_positions == [(2, 32, first_lr)]
        assert (second["epoch"], second["global_step"]) == (4, 64)
        assert second["scheduler_state_dict"]["last_epoch"] == 4
        assert second["optimizer_state_dict"]["param_groups"][0]["lr"] == pytest.approx(
            base_lr * (1 + math.cos(4 * math.pi / 625)) / 2
        )
    assert_exact(load_state(run_dir / "final_model.pt"), second["policy_state_dict"])


def fastdsac_config(training_config, run_dir, **overrides):
    settings = {
        "fastdsac.enabled": "true",
        "fastdsac.buffer_size": 8,
        "fastdsac.batch_size": 4,
        "fastdsac.utd": "null",
        "fastdsac.num_updates": 1,
        "fastdsac.num_steps": 1,
        "fastdsac.learning_starts": 0,
        "fastdsac.actor_hidden_dim": 16,
        "fastdsac.critic_hidden_dim": 16,
        "fastdsac.critic_obs_embed_dim": 16,
        "fastdsac.actor_update_interval": 1,
        "fastdsac.alpha_update_interval": 1,
        "fastdsac.target_entropy_end": -1.0,
        "fastdsac.target_entropy_anneal_steps": 16,
        "fastdsac.target_entropy_anneal_start_frac": 0,
    }
    return training_config(run_dir, **(settings | overrides))


def test_fastdsac_weights_warm_start(tmp_path, monkeypatch, training_config):
    run_dir = tmp_path / "fastdsac"
    rl.train(rl.ENV_NAME, fastdsac_config(training_config, run_dir))
    weights_path = run_dir / "fastdsac_model.pt"
    best_path = run_dir / rl.FASTDSAC_BEST_MODEL_PATH
    source = load_state(weights_path)
    assert source["stats"]["updates"] == 1
    assert_exact(load_state(run_dir / "models" / "fastdsac_model.pt")["actor"], source["actor"])
    assert (run_dir / "config.yaml").is_file()
    assert not (run_dir / "trainer_state.pt").exists()
    assert not (run_dir / "snapshots").exists()
    best = load_state(best_path)
    torch.save({**best, "best_score": 100.0}, best_path)
    best_bytes = best_path.read_bytes()

    # A portable checkpoint may carry nested DDP and compile prefixes.
    weights = dict(source)
    for key in ("actor", "critic", "target_critic"):
        weights[key] = {f"module._orig_mod.{name}": tensor for name, tensor in source[key].items()}
    portable = tmp_path / "portable.pt"
    torch.save(weights, portable)
    args = fastdsac_config(training_config, run_dir, **{
        "load_model_path": str(portable),
        "vec.num_envs": 2,
        "env.num_agents": 8,
        "fastdsac.buffer_size": 12,
        "fastdsac.replay_compact_next_obs": "true",
        "fastdsac.total_timesteps": 800,
        "fastdsac.learning_starts": 2,
        "fastdsac.actor_lr": 0.0004,
        "fastdsac.critic_lr": 0.0007,
        "fastdsac.alpha_lr": 0.0009,
        "train.stop_after_epochs": 3,
    })
    rounds = []
    run = rl.run_fastdsac
    report = rl.FastDSACMonitor.report

    def observe(collector, replay, learner, monitor, config, start_round, stop_round, stats):
        assert start_round == 0
        assert learner.args.total_rounds == 100
        assert replay.buffer_size == 12 and replay.replay_compact_next_obs
        assert not replay.valid_counts.any()
        initial_lrs = [float(getattr(learner, key).param_groups[0]["lr"]) for key in rl.FASTDSAC_OPTIMIZERS]
        assert initial_lrs == pytest.approx([0.0004, 0.0007, 0.0009])

        def check_round(self, collection_round, stats, **kwargs):
            rounds.append((collection_round, stats["valid_transitions"], stats["updates"]))
            if collection_round <= 2:
                assert_exact(learner.actor.state_dict(), source["actor"])
                for key, tensor in source["actor"].items():
                    module, name = key.rsplit(".", 1)
                    assert_exact(getattr(learner.actor_detach.get_submodule(module), name), tensor)
                assert_exact(learner.qnet.state_dict(), source["critic"])
                assert_exact(learner.qnet_target.state_dict(), source["target_critic"])
                assert_exact(learner.log_alpha, source["log_alpha"])
                assert learner.target_entropy_tensor.item() == pytest.approx(-2.2)
                for key, scheduler_key, lr in zip(rl.FASTDSAC_OPTIMIZERS, rl.FASTDSAC_SCHEDULERS, initial_lrs):
                    optimizer = getattr(learner, key)
                    assert not optimizer.state
                    assert float(optimizer.param_groups[0]["lr"]) == lr
                    assert getattr(learner, scheduler_key).last_epoch == 0
            else:
                assert all(getattr(learner, key).last_epoch == 1 for key in rl.FASTDSAC_SCHEDULERS)
            return report(self, collection_round, stats, **kwargs)

        monkeypatch.setattr(rl.FastDSACMonitor, "report", check_round)
        return run(collector, replay, learner, monitor, config, start_round, stop_round, stats)

    monkeypatch.setattr(rl, "run_fastdsac", observe)
    stats = rl.train(rl.ENV_NAME, args)
    assert [(round_index, updates) for round_index, _, updates in rounds] == [(1, 0), (2, 0), (3, 1)]
    assert 0 < rounds[0][1] < rounds[1][1] < rounds[2][1]
    assert stats["actor_updates"] == stats["alpha_updates"] == 1
    assert stats["losses"]["target_entropy"] == pytest.approx(-1.6)
    saved = load_state(weights_path)
    assert saved["stats"]["agent_steps"] == 24
    assert any(not torch.equal(value, source["critic"][key]) for key, value in saved["critic"].items())
    assert best_path.read_bytes() == best_bytes

    mismatched = fastdsac_config(training_config, run_dir, **{
        "load_model_path": str(portable), "fastdsac.action_distribution": "gaussian",
    })
    with pytest.raises(APIUsageError, match=r"fastdsac\.action_distribution"):
        rl.train(rl.ENV_NAME, mismatched)


@pytest.mark.parametrize("legacy", [False, True])
def test_fastdsac_full_segmented_training(tmp_path, monkeypatch, training_config, legacy):
    run_dir = tmp_path / "fastdsac_full"
    overrides = {"fastdsac.checkpoint_format": "full"}
    rl.train(rl.ENV_NAME, fastdsac_config(training_config, run_dir, **overrides))
    path = run_dir / "trainer_state.pt"
    first = load_state(path)
    if legacy:
        old_state = load_state(path)
        del old_state["target_entropy"]
        del old_state["model"]["fastdsac_args"]["weights_warm_start"]
        del old_state["model"]["fastdsac_args"]["snapshot_interval_steps"]
        del old_state["model"]["config"]["fastdsac"]["snapshot_interval_steps"]
        torch.save(old_state, path)
        overrides["train.resume_state_path"] = str(path)
    run = rl.run_fastdsac

    def observe(collector, replay, learner, monitor, config, start_round, stop_round, stats):
        assert (start_round, stop_round, stats["agent_steps"]) == (2, 4, 8)
        assert stats["updates"] == first["model"]["stats"]["updates"] == 1
        assert_exact(replay.valid_counts, first["replay"]["valid_counts"])
        assert_exact(learner.actor.state_dict(), first["model"]["actor"])
        assert_exact(learner.qnet.state_dict(), first["model"]["critic"])
        assert_exact(learner.qnet_target.state_dict(), first["model"]["target_critic"])
        assert_exact(learner.log_alpha, first["model"]["log_alpha"])
        assert_exact(learner.target_entropy_tensor, first["target_entropy"])
        assert_exact(torch.get_rng_state(), first["rng_state"]["torch"])
        for key in rl.FASTDSAC_OPTIMIZERS:
            assert_exact(getattr(learner, key).state_dict(), first["optimizers"][key])
        for key in rl.FASTDSAC_SCHEDULERS:
            assert_exact(getattr(learner, key).state_dict(), first["schedulers"][key])
        return run(collector, replay, learner, monitor, config, start_round, stop_round, stats)

    monkeypatch.setattr(rl, "run_fastdsac", observe)
    rl.train(rl.ENV_NAME, fastdsac_config(training_config, run_dir, **overrides))
    second = load_state(path)
    assert second["collection_round"] == 4
    assert second["model"]["stats"]["agent_steps"] == 16
    assert second["model"]["stats"]["updates"] == 3
    assert second["schedulers"]["q_scheduler"]["last_epoch"] == 3


def test_fastdsac_full_resume_after_weight_warmup(tmp_path, training_config):
    source_dir = tmp_path / "source"
    rl.train(rl.ENV_NAME, fastdsac_config(training_config, source_dir))
    stage_dir = tmp_path / "stage"
    stage_settings = {"fastdsac.checkpoint_format": "full", "fastdsac.learning_starts": 2}
    rl.train(rl.ENV_NAME, fastdsac_config(
        training_config, stage_dir, **stage_settings, load_model_path=str(source_dir / "fastdsac_model.pt")
    ))
    warmed = load_state(stage_dir / "trainer_state.pt")
    assert warmed["collection_round"] == 2
    assert warmed["model"]["stats"]["valid_transitions"] > 0
    assert warmed["model"]["stats"]["updates"] == 0
    assert warmed["schedulers"]["q_scheduler"]["last_epoch"] == 0

    stats = rl.train(rl.ENV_NAME, fastdsac_config(
        training_config, stage_dir, **stage_settings, **{"train.stop_after_epochs": 1}
    ))
    resumed = load_state(stage_dir / "trainer_state.pt")
    assert resumed["collection_round"] == 3
    assert stats["updates"] == resumed["schedulers"]["q_scheduler"]["last_epoch"] == 1


def test_fastdsac_snapshots_and_weights_warm_start(tmp_path, monkeypatch, training_config):
    source_dir = tmp_path / "source"
    options = {"fastdsac.snapshot_interval_steps": 3, "train.stop_after_epochs": 3}
    args = fastdsac_config(training_config, source_dir, **options)
    rl.train(rl.ENV_NAME, args)
    snapshots = sorted((source_dir / "snapshots").iterdir())
    assert [path.name for path in snapshots] == [
        f"fastdsac_model_step_{step:013d}.pt" for step in (3, 6, 12)
    ]
    first, second, third = [torch.load(path, map_location="cpu", weights_only=True) for path in snapshots]
    assert [model["stats"]["agent_steps"] for model in (first, second, third)] == [4, 8, 12]
    latest = load_state(source_dir / "models" / "fastdsac_model.pt")
    assert third.keys() == latest.keys() == {
        "actor", "critic", "target_critic", "log_alpha", "config", "fastdsac_args", "stats",
    }
    for key in ("actor", "critic", "target_critic", "log_alpha"):
        assert_exact(third[key], latest[key])
    assert any(not torch.equal(tensor, third["actor"][key]) for key, tensor in first["actor"].items())

    args["load_model_path"] = str(snapshots[-1])
    eval_args, config_path = rl.drive_benchmark.load_checkpoint_architecture(args)
    assert config_path == str(source_dir / "config.yaml")
    vecenv = rl.load_env(eval_args)
    try:
        eval_actor = rl.load_policy(eval_args, vecenv)
        cosim_config = rl.drive_arch.load_checkpoint_config(rl.drive_arch.checkpoint_config_path(snapshots[-1]))
        cosim_actor = rl.drive_arch.load_cosim_policy(vecenv.driver_env, cosim_config, third, "cpu")
        assert_exact(eval_actor.state_dict(), third["actor"])
        assert_exact(cosim_actor.state_dict(), third["actor"])
    finally:
        vecenv.close()

    original_files = {path: path.read_bytes() for path in snapshots}
    run = rl.run_fastdsac

    def observe(collector, replay, learner, monitor, config, start_round, stop_round, stats):
        assert (start_round, stats["agent_steps"]) == (0, 0)
        assert_exact(learner.actor.state_dict(), third["actor"])
        return run(collector, replay, learner, monitor, config, start_round, stop_round, stats)

    monkeypatch.setattr(rl, "run_fastdsac", observe)
    warm_args = fastdsac_config(
        training_config, source_dir, load_model_path=str(snapshots[-1]),
        **(options | {"train.stop_after_epochs": 4}),
    )
    rl.train(rl.ENV_NAME, warm_args)
    assert all(path.read_bytes() == original for path, original in original_files.items())
    assert sorted((source_dir / "snapshots").iterdir()) == [
        *snapshots, source_dir / "snapshots" / "fastdsac_model_step_0000000000015.pt",
    ]


def test_fastdsac_full_resume_preserves_snapshot_progress(tmp_path, monkeypatch, training_config):
    run_dir = tmp_path / "full_snapshots"
    options = {"fastdsac.checkpoint_format": "full", "fastdsac.snapshot_interval_steps": 7}
    rl.train(rl.ENV_NAME, fastdsac_config(training_config, run_dir, **options))
    state_path = run_dir / "trainer_state.pt"
    assert load_state(state_path)["last_snapshot_bucket"] == 1
    first = run_dir / "snapshots" / "fastdsac_model_step_0000000000007.pt"
    original = first.read_bytes()
    save_snapshot = rl.save_fastdsac_snapshot
    resumed_milestones = []

    def observe(args, learner, stats, milestone_steps):
        resumed_milestones.append(milestone_steps)
        return save_snapshot(args, learner, stats, milestone_steps)

    monkeypatch.setattr(rl, "save_fastdsac_snapshot", observe)
    rl.train(rl.ENV_NAME, fastdsac_config(
        training_config, run_dir, **{"fastdsac.checkpoint_format": "full"},
    ))
    assert resumed_milestones == [14]
    assert load_state(state_path)["last_snapshot_bucket"] == 2
    assert first.read_bytes() == original


def test_fastdsac_zero_disables_snapshots(tmp_path, training_config):
    rl.train(rl.ENV_NAME, fastdsac_config(
        training_config, tmp_path, **{"fastdsac.snapshot_interval_steps": 0},
    ))
    assert not (tmp_path / "snapshots").exists()


@pytest.mark.parametrize("value", [-1, "true", "1.5", "'1000'", "[1000]"])
def test_fastdsac_invalid_snapshot_interval(tmp_path, training_config, value):
    with pytest.raises(APIUsageError, match=r"fastdsac\.snapshot_interval_steps"):
        fastdsac_config(training_config, tmp_path, **{"fastdsac.snapshot_interval_steps": value})


@pytest.mark.parametrize("interval", [None, 0])
def test_ppo_snapshots_disabled(tmp_path, training_config, interval):
    options = {} if interval is None else {"train.snapshot_interval_steps": interval}
    rl.train(rl.ENV_NAME, training_config(tmp_path, **options))
    assert not (tmp_path / "snapshots").exists()
    assert "last_snapshot_bucket" not in load_state(tmp_path / "trainer_state.pt")


def test_ppo_snapshots_and_loading(tmp_path, monkeypatch, training_config):
    run_dir = tmp_path / "ppo"
    options = {"train.snapshot_interval_steps": 10}
    args = training_config(run_dir, **options)
    rl.train(rl.ENV_NAME, args)
    snapshots = sorted((run_dir / "snapshots").iterdir())
    assert [path.name for path in snapshots] == [
        f"ppo_model_step_{step:013d}.pt" for step in (10, 30)
    ]
    weights = load_state(snapshots[-1])
    assert_exact(weights, load_state(run_dir / "final_model.pt"))
    original_files = {path: path.read_bytes() for path in snapshots}
    args["load_model_path"] = str(snapshots[-1])
    eval_args, config_path = rl.drive_benchmark.load_checkpoint_architecture(args)
    assert config_path == str(run_dir / "config.yaml")
    vecenv = rl.load_env(eval_args)
    try:
        eval_policy = rl.load_policy(eval_args, vecenv)
        cosim_config = rl.drive_arch.load_checkpoint_config(rl.drive_arch.checkpoint_config_path(snapshots[-1]))
        cosim_policy = rl.drive_arch.load_cosim_policy(vecenv.driver_env, cosim_config, weights, "cpu")
        assert_exact(eval_policy.state_dict(), weights)
        assert_exact(cosim_policy.state_dict(), weights)
    finally:
        vecenv.close()

    # Load a historical snapshot with a new optimizer and attempt its milestone again.
    target = tmp_path / "warm"
    evaluate = rl.PPOTrainer.evaluate

    def observe(trainer):
        if trainer.epoch == 0:
            assert_exact(trainer.uncompiled_policy.state_dict(), load_state(snapshots[0]))
            assert not trainer.optimizer.state
        return evaluate(trainer)

    monkeypatch.setattr(rl.PPOTrainer, "evaluate", observe)
    rl.train(rl.ENV_NAME, training_config(target, load_model_path=str(snapshots[0]), **options))
    rl.save_atomic_snapshot(str(snapshots[0]), lambda: weights)
    assert all(path.read_bytes() == original for path, original in original_files.items())


@pytest.mark.parametrize("resume_interval,legacy,expected", [(10, False, [40, 60]), (7, False, [42, 63]), (10, True, [40, 60])])
def test_ppo_snapshot_resume(tmp_path, monkeypatch, training_config, resume_interval, legacy, expected):
    rl.train(rl.ENV_NAME, training_config(tmp_path, **{"train.snapshot_interval_steps": 10}))
    state_path = tmp_path / "trainer_state.pt"
    state = load_state(state_path)
    assert state["snapshot_interval_steps"] == 10
    assert state["last_snapshot_bucket"] == 3
    if legacy:
        del state["snapshot_interval_steps"]
        del state["last_snapshot_bucket"]
        torch.save(state, state_path)
    original_files = {path: path.read_bytes() for path in (tmp_path / "snapshots").iterdir()}
    milestones = []
    save_snapshot = rl.PPOTrainer.save_policy_snapshot

    def observe(trainer, milestone_steps):
        milestones.append(milestone_steps)
        return save_snapshot(trainer, milestone_steps)

    monkeypatch.setattr(rl.PPOTrainer, "save_policy_snapshot", observe)
    rl.train(rl.ENV_NAME, training_config(tmp_path, **{"train.snapshot_interval_steps": resume_interval}))
    assert milestones == expected
    state = load_state(state_path)
    assert state["snapshot_interval_steps"] == resume_interval
    assert state["last_snapshot_bucket"] == 64 // resume_interval
    assert all(path.read_bytes() == original for path, original in original_files.items())


@pytest.mark.parametrize("value", [-1, "true", "1.5", "'1000'", "[1000]"])
def test_ppo_invalid_snapshot_interval(tmp_path, training_config, value):
    with pytest.raises(APIUsageError, match=r"train\.snapshot_interval_steps"):
        training_config(tmp_path, **{"train.snapshot_interval_steps": value})