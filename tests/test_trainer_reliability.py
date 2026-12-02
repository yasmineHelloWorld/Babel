import threading

import pytest

from backend.trainer import BabelTrainer


def test_trainer_serializes_concurrent_steps():
    trainer = BabelTrainer(seed=5, batch_size=8, log_enabled=False)
    barrier = threading.Barrier(3)
    errors = []

    def run():
        try:
            barrier.wait(timeout=5)
            trainer.train_step()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    barrier.wait(timeout=5)
    for thread in threads:
        thread.join(timeout=30)

    assert not errors
    assert trainer.current_stats().epoch == 2
    trainer.close()
    trainer.close()


def test_logs_are_unique_per_trainer(tmp_path):
    first = BabelTrainer(seed=1, log_enabled=True, log_dir=tmp_path)
    second = BabelTrainer(seed=1, log_enabled=True, log_dir=tmp_path)
    logs = {first.log_path, second.log_path}
    assert None not in logs
    assert len(logs) == 2
    first.close()
    second.close()


def test_invalid_trainer_arguments():
    with pytest.raises(ValueError):
        BabelTrainer(batch_size=0, log_enabled=False)
    with pytest.raises(ValueError):
        BabelTrainer(rival_lr_mult=0, log_enabled=False)


def test_skip_and_judge_validate_arguments():
    trainer = BabelTrainer(seed=3, log_enabled=False)
    with pytest.raises(ValueError):
        trainer.skip(0)
    with pytest.raises(RuntimeError):
        trainer.answer_judge(0)
    trainer.start_judge()
    with pytest.raises(ValueError):
        trainer.answer_judge(4)
    trainer.close()
