from human_chess.config import Settings, get_settings


def test_default_settings():
    s = get_settings()
    assert isinstance(s, Settings)
    assert s.num_res_blocks == 12
    assert s.num_channels == 128
    assert s.se_ratio == 4
    assert s.policy_size == 1858
    assert s.guardrail_depth == 8
    assert s.guardrail_cp_threshold == 200
    assert s.min_elo == 2550
