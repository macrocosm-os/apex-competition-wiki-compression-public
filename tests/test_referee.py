"""The whole loop in one process: the real player server, the real referee, a synthetic pool."""

import base64
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

import launch
from gym_v1.client import PlayerClient
from gym_v1.player import _make_handler
from gym_v1.referee import RefereeContext
from helpers import (
    FakePlayer,
    bigram_model,
    build_pool,
    constant_model,
    infinite_model,
    nan_model,
    noisy_model,
    shared_rows_model,
    random_weights_model,
    save,
    synthetic_text,
    uniform_model,
)
from pool import Pool
from referee import MAX_RELATIVE_GAP, RECORD_FORMAT, CompressionReferee
from read_records import load, summarise

TRAIN_TEXT = synthetic_text(200_000, 11)
CONFIG = {"seed": 5, "num_chunks": 32, "deadline_ms": 60_000}


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    return Pool(build_pool(tmp_path_factory.mktemp("pool")))


def _serve(player):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(player, "/health"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _evaluate(pool, url, tmp_path, config=None):
    config = {**CONFIG, **(config or {})}
    ctx = RefereeContext(match_id="test", seed=0, config=config, player_urls=[url], num_players=1)
    referee = CompressionReferee(pool=pool, history_dir=tmp_path / "history")
    return referee.play_game(ctx, [PlayerClient(url)])


def _evaluate_model(pool, model, tmp_path, config=None):
    server, url = _serve(launch.CompressionPlayer(save(model, tmp_path / "submission.onnx")))
    try:
        return _evaluate(pool, url, tmp_path, config)
    finally:
        server.shutdown()
        server.server_close()


def test_reference_predictor_scores_above_zero(pool, tmp_path):
    result = _evaluate_model(pool, bigram_model(TRAIN_TEXT), tmp_path)
    details = result.metadata["details"]
    assert result.terminal_reason == "completed" and result.winner == 0
    assert result.raw_scores[0] > 0
    assert details["compressed_bytes"] < details["original_bytes"]
    assert [(c["call"], c["status"]) for c in details["calls"]] == [
        ("compress", "ok"), ("decompress", "ok"), ("independence", "ok")
    ]
    assert details["independence"] == {"passed": True, "chunks": CONFIG["num_chunks"] // 2, "max_relative_gap": 0.0}


def test_same_submission_same_round_same_score(pool, tmp_path):
    first = _evaluate_model(pool, bigram_model(TRAIN_TEXT), tmp_path)
    second = _evaluate_model(pool, bigram_model(TRAIN_TEXT), tmp_path)
    assert first.raw_scores == second.raw_scores


def test_better_predictor_scores_higher(pool, tmp_path):
    bigram = _evaluate_model(pool, bigram_model(TRAIN_TEXT), tmp_path).raw_scores[0]
    constant = _evaluate_model(pool, constant_model(TRAIN_TEXT), tmp_path).raw_scores[0]
    assert bigram > constant > 0


@pytest.mark.parametrize(
    "build, reason",
    [
        (uniform_model, "no_compression"),
        (nan_model, "no_compression"),
        (infinite_model, "no_compression"),
        (random_weights_model, "no_compression"),
        (lambda: noisy_model(TRAIN_TEXT), "not_lossless"),
    ],
    ids=["uniform", "nan", "infinite", "random_weights", "noisy"],
)
def test_predictors_that_do_not_compress_losslessly_score_zero(pool, tmp_path, build, reason):
    result = _evaluate_model(pool, build(), tmp_path)
    assert result.raw_scores == [0.0] and result.winner == -1
    assert result.terminal_reason == reason


# The platform's StandardEvalMetadata (apex-mvp common/models/api/eval_metadata.py): a payload that
# breaks it is stored without its units and metrics.
UNIT_KEYS = {"id", "parent_id", "type", "index", "label", "category", "outcome", "duration_seconds", "steps",
             "sample_count", "details"}
UNIT_TYPES = {"match", "game", "task", "subset", "instance", "completion", "other"}


def _assert_platform_envelope(metadata):
    unit_ids = {u["id"] for u in metadata["units"]}
    for unit in metadata["units"]:
        assert set(unit) <= UNIT_KEYS and unit["type"] in UNIT_TYPES
    for metric in metadata["metrics"]:
        assert metric["unit_id"] in unit_ids and isinstance(metric["value"], (int, float))
    assert not metadata["capabilities"]["score_distribution"] or metadata["metrics"]


def test_metadata_fits_the_platform_envelope(pool, tmp_path):
    scored = _evaluate_model(pool, bigram_model(TRAIN_TEXT), tmp_path).metadata
    _assert_platform_envelope(scored)
    assert scored["metrics"] and scored["capabilities"]["score_distribution"]
    failed = _evaluate_model(pool, bigram_model(TRAIN_TEXT), tmp_path, {"deadline_ms": 1}).metadata
    _assert_platform_envelope(failed)
    assert not failed["metrics"]


def test_a_model_that_shares_between_chunks_scores_zero(pool, tmp_path):
    result = _evaluate_model(pool, shared_rows_model(TRAIN_TEXT), tmp_path)
    independence = result.metadata["details"]["independence"]
    assert result.raw_scores == [0.0] and result.winner == -1
    assert result.terminal_reason == "chunk_dependence"
    assert not independence["passed"] and independence["max_relative_gap"] > MAX_RELATIVE_GAP


def test_missing_code_lengths_fail_the_independence_check(pool, tmp_path):
    player = launch.CompressionPlayer(save(bigram_model(TRAIN_TEXT), tmp_path / "submission.onnx"))
    fake = FakePlayer(lambda o: {k: v for k, v in player.act(o, 60_000).items() if k != "bits"})
    try:
        result = _evaluate(pool, fake.url, tmp_path)
    finally:
        fake.close()
    assert result.raw_scores == [0.0] and result.terminal_reason == "chunk_dependence"


def test_rejected_model_never_becomes_ready(tmp_path):
    path = tmp_path / "submission.onnx"
    path.write_bytes(b"not a model")
    player = launch.CompressionPlayer(path)
    assert not player.is_ready()
    assert "error" in player.act({"op": "compress", "chunks": ["QQ=="]}, 1000)


def test_call_past_the_deadline_scores_zero(pool, tmp_path):
    result = _evaluate_model(pool, bigram_model(TRAIN_TEXT), tmp_path, {"deadline_ms": 1})
    assert result.raw_scores == [0.0]
    assert result.terminal_reason in {"compress_failed", "decompress_failed"}


def _echo(observation):
    """Hands the text back as its own 'compressed' stream."""
    if observation["op"] == "compress":
        return {"payloads": observation["chunks"]}
    return {"chunks": observation["payloads"]}


def _tiny(observation):
    """Claims one-byte streams, then answers decompress with nothing useful."""
    if observation["op"] == "compress":
        return {"payloads": ["QQ=="] * len(observation["chunks"])}
    return {"chunks": ["QQ=="] * len(observation["payloads"])}


HOSTILE = {
    "echo": _echo,
    "tiny_streams": _tiny,
    "none": lambda o: None,
    "string": lambda o: "payloads",
    "number": lambda o: 1e308,
    "error_object": lambda o: {"error": "boom"},
    "wrong_key": lambda o: {"streams": []},
    "not_a_list": lambda o: {"payloads": "AAAA", "chunks": "AAAA"},
    "too_few": lambda o: {"payloads": ["AAAA"], "chunks": ["AAAA"]},
    "too_many": lambda o: {"payloads": ["AAAA"] * 5000, "chunks": ["AAAA"] * 5000},
    "wrong_types": lambda o: {"payloads": [None, 3, {}, []] * 8, "chunks": [None] * 32},
    "bad_base64": lambda o: {"payloads": ["@@@@"] * 32, "chunks": ["@@@@"] * 32},
    "oversized": lambda o: {"payloads": ["A" * 400_000] * 32, "chunks": ["A" * 400_000] * 32},
    "nested": lambda o: {"payloads": [[[[[["A"]]]]]] * 32},
    "not_json": lambda o: b"\xff\xfe not json",
    "empty_body": lambda o: b"",
}


@pytest.mark.parametrize("name", sorted(HOSTILE))
def test_malformed_player_responses_score_zero(pool, tmp_path, name):
    fake = FakePlayer(HOSTILE[name])
    try:
        result = _evaluate(pool, fake.url, tmp_path)
    finally:
        fake.close()
    assert result.raw_scores == [0.0] and result.winner == -1
    assert result.terminal_reason != "completed"


def test_player_sees_text_but_no_seed_or_reference(pool, tmp_path):
    fake = FakePlayer(_echo)
    try:
        _evaluate(pool, fake.url, tmp_path)
    finally:
        fake.close()
    compress, decompress = fake.observations
    assert set(compress) == {"op", "chunks"}
    assert set(decompress) == {"op", "payloads", "chunk_bytes"}
    assert all(len(base64.b64decode(c)) == pool.block_bytes for c in compress["chunks"])


def test_records_match_the_result(pool, tmp_path):
    result = _evaluate_model(pool, bigram_model(TRAIN_TEXT), tmp_path)
    details = result.metadata["details"]
    path = tmp_path / "history" / "bands.jsonl"
    rows = load(path)
    assert len(rows) == len(result.metadata["units"]) == details["history_rows"]
    assert all(row["format"] == RECORD_FORMAT for row in rows)
    assert sorted(row["band"] for row in rows) == list(range(len(rows)))
    assert sum(row["chunks"] for row in rows) == CONFIG["num_chunks"]
    assert {"index", "stratum"}.isdisjoint(k for row in rows for k in row)
    assert sum(row["compressed_bytes"] for row in rows) == details["compressed_bytes"]
    assert sum(row["reference_bytes"] for row in rows) == details["reference_bytes"]
    summary = summarise(rows)
    assert summary["raw_score"] == pytest.approx(result.raw_scores[0], rel=1e-5)
    text = path.read_text() + json.dumps(result.metadata)
    assert "seed" not in text and "offset" not in text


def test_unwritable_history_leaves_the_score_unchanged(pool, tmp_path):
    scored = _evaluate_model(pool, bigram_model(TRAIN_TEXT), tmp_path)
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where the history directory should be")
    server, url = _serve(launch.CompressionPlayer(tmp_path / "submission.onnx"))
    try:
        ctx = RefereeContext(match_id="test", seed=0, config=CONFIG, player_urls=[url], num_players=1)
        unrecorded = CompressionReferee(pool=pool, history_dir=blocked / "history").play_game(ctx, [PlayerClient(url)])
    finally:
        server.shutdown()
        server.server_close()
    assert unrecorded.raw_scores == scored.raw_scores
    assert unrecorded.metadata["details"]["history_rows"] == 0


def test_history_can_be_switched_off(pool, tmp_path):
    result = _evaluate_model(pool, bigram_model(TRAIN_TEXT), tmp_path, {"record_history": False})
    assert result.raw_scores[0] > 0 and not (tmp_path / "history").exists()
