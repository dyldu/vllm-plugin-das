"""CPU qualification of the path-only static LPLB startup interface."""
import copy
from pathlib import Path

import pytest
import torch

from hcu_vllm_das import static_eplb_runtime as runtime
from hcu_vllm_das import static_lplb_artifact as importer
from hcu_vllm_das.static_lplb_config import STATIC_PROBS_ENV, static_probs_path
from test_pcp_merge_contracts import publication
from test_static_lplb_runtime import config


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    monkeypatch.delenv(STATIC_PROBS_ENV, raising=False)
    monkeypatch.delenv('VLLM_HCU_DSV41_STATIC_LPLB', raising=False)
    monkeypatch.setenv('VLLM_MOE_ROUTING_SIMULATION_STRATEGY', '')
    assert not torch.cuda.is_initialized()
    yield
    assert not torch.cuda.is_initialized()


def write_artifact(directory, *, redundant=32, name='probabilities.pt', **metadata):
    mapping = torch.cat((torch.arange(384), torch.arange(redundant) % 384))
    mapping = mapping.repeat(40, 1)
    mass = torch.ones(mapping.shape, dtype=torch.float32)
    if redundant:
        mass[:, :min(redundant, 384)] = .25
        mass[:, 384:] = .75
    payload = dict(physical_to_logical_map=mapping, physical_mass=mass,
                   ep_size=8, model_name='/models/fp8')
    payload.update(metadata)
    path = directory / name
    torch.save(payload, path)
    return path


@pytest.fixture
def env_config(tmp_path, monkeypatch):
    path = write_artifact(tmp_path)
    monkeypatch.setenv(STATIC_PROBS_ENV, str(path))
    cfg = config()
    cfg.additional_config = {}
    return cfg, path


@pytest.mark.parametrize('redundant', [0, 16, 32])
def test_path_only_infers_physical_capacity_without_boolean_or_json(tmp_path, monkeypatch, redundant):
    path = write_artifact(tmp_path, redundant=redundant)
    monkeypatch.setenv(STATIC_PROBS_ENV, str(path))
    cfg = config()
    cfg.additional_config = {}
    options = runtime.read_options(cfg)
    assert options.static_probs_path == str(path)
    assert options.num_redundant_experts == redundant
    assert options.static_dispatch_policy == 'weighted'
    assert not options.recording
    assert cfg.additional_config == {}
    assert runtime.static_lplb_enabled(cfg) and runtime.validate_config(cfg)
    assert runtime.moe_eplb_kwargs(cfg, 'model.layers.0.ffn.experts') == {
        'enable_eplb': True, 'num_redundant_experts': redundant}
    assert runtime.load_lplb_artifact(cfg).num_physical_experts == 384 + redundant


@pytest.mark.parametrize('additional', [None, {}])
def test_path_only_does_not_require_an_additional_config_object(env_config, additional):
    cfg, _ = env_config
    cfg.additional_config = additional
    assert runtime.read_options(cfg).num_redundant_experts == 32


def test_path_entry_is_a_path_not_a_boolean(tmp_path, monkeypatch):
    write_artifact(tmp_path, name='0')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(STATIC_PROBS_ENV, '0')
    cfg = config()
    cfg.additional_config = {}
    assert static_probs_path() == str(tmp_path / '0')
    assert runtime.read_options(cfg).num_redundant_experts == 32


@pytest.mark.parametrize('value', [None, ''])
def test_absent_path_keeps_unconfigured_model_unselected(monkeypatch, value):
    if value is not None:
        monkeypatch.setenv(STATIC_PROBS_ENV, value)
    cfg = config()
    cfg.additional_config = {}
    assert static_probs_path() is None
    assert runtime.read_options(cfg) is None
    assert not runtime.enabled(cfg) and not runtime.static_lplb_enabled(cfg)


def test_whitespace_path_is_rejected(monkeypatch):
    monkeypatch.setenv(STATIC_PROBS_ENV, ' \t ')
    with pytest.raises(ValueError, match=STATIC_PROBS_ENV):
        static_probs_path()


def test_environment_and_legacy_entry_have_identical_artifact_contract(env_config, monkeypatch):
    cfg, path = env_config
    env_artifact = runtime.load_lplb_artifact(cfg)
    env_options = runtime.read_options(cfg)
    env_kwargs = runtime.moe_eplb_kwargs(cfg, 'model.layers.39.ffn.experts')
    monkeypatch.delenv(STATIC_PROBS_ENV)
    monkeypatch.setenv('VLLM_HCU_DSV41_STATIC_LPLB', '1')
    legacy = config()
    legacy.additional_config['hcu_static_eplb']['static_probs_path'] = str(path)
    legacy_artifact = runtime.load_lplb_artifact(legacy)
    legacy_options = runtime.read_options(legacy)
    assert runtime.validate_config(legacy)
    assert env_artifact.fingerprint() == legacy_artifact.fingerprint()
    assert torch.equal(env_artifact.replica_map, legacy_artifact.replica_map)
    assert torch.equal(env_artifact.cdf, legacy_artifact.cdf)
    assert env_options.num_redundant_experts == legacy_options.num_redundant_experts == 32
    assert env_options.static_dispatch_policy == legacy_options.static_dispatch_policy == 'weighted'
    assert env_kwargs == runtime.moe_eplb_kwargs(legacy, 'model.layers.39.ffn.experts')


def test_artifact_is_read_once_and_retains_the_same_snapshot_after_file_replacement(env_config, monkeypatch):
    cfg, path = env_config
    reads = []
    original = Path.read_bytes

    def read_bytes(candidate):
        if candidate == path:
            reads.append(candidate)
        return original(candidate)

    monkeypatch.setattr(Path, 'read_bytes', read_bytes)
    assert runtime.read_options(cfg).num_redundant_experts == 32
    first = runtime.load_lplb_artifact(cfg)
    fingerprint = first.fingerprint()
    cdf = first.cdf
    assert runtime.load_lplb_artifact(cfg) is first
    assert len(reads) == 1
    # Replacing the path must not silently resize or change an already selected model.
    write_artifact(path.parent, redundant=16, name=path.name)
    assert runtime.read_options(cfg).num_redundant_experts == 32
    assert runtime.load_lplb_artifact(cfg) is first
    assert first.fingerprint() == fingerprint and torch.equal(first.cdf, cdf)
    assert len(reads) == 1
    fresh = config()
    fresh.additional_config = {}
    assert runtime.read_options(fresh).num_redundant_experts == 16
    assert runtime.load_lplb_artifact(fresh).fingerprint() != fingerprint
    assert len(reads) == 2


def test_actual_core_config_accepts_the_private_immutable_import_cache(env_config):
    from vllm.config import CompilationConfig, VllmConfig

    fixture_cfg, _ = env_config
    # Construct a real Core configuration without downloading or initializing a model.
    cfg = VllmConfig(compilation_config=CompilationConfig(mode=0))
    cfg.model_config = fixture_cfg.model_config
    cfg.additional_config = {}
    assert runtime.read_options(cfg).num_redundant_experts == 32
    cached = getattr(cfg, runtime._ENV_IMPORT_ATTR)
    assert runtime.load_lplb_artifact(cfg) is cached[1]
    assert cfg.additional_config == {}


def test_matching_explicit_legacy_declarations_are_optional(env_config):
    cfg, path = env_config
    cfg.additional_config['hcu_static_eplb'] = dict(
        static_probs_path=str(path), static_probs_ep_size=8,
        num_redundant_experts=32, static_dispatch_policy='weighted')
    assert runtime.read_options(cfg).num_redundant_experts == 32
    assert runtime.validate_config(cfg)


@pytest.mark.parametrize('payload,reason', [
    ({'static_probs_path': '/different/probabilities.pt'}, 'paths disagree'),
    ({'num_redundant_experts': 16}, 'redundancy'),
    ({'num_redundant_experts': True}, 'redundancy'),
    ({'expert_map_path': '/tmp/placement.json'}, 'legacy placement'),
    ({'expert_map_record_path': '/tmp/counts.json'}, 'legacy placement'),
    ({'static_dispatch_policy': 'nearest'}, 'must be weighted'),
    ({'record_start_file': '/tmp/start'}, 'calibration mode'),
    ({'unknown_option': 1}, 'unknown'),
])
def test_environment_rejects_conflicting_or_invalid_legacy_options(env_config, payload, reason):
    cfg, _ = env_config
    cfg.additional_config['hcu_static_eplb'] = payload
    with pytest.raises(ValueError, match=reason):
        runtime.read_options(cfg)


@pytest.mark.parametrize('problem,reason', [
    ('missing_mass', 'physical_mass'),
    ('negative_mass', 'nonnegative'),
    ('nonfinite_mass', 'finite'),
    ('wrong_layers', 'expected shape'),
    ('missing_expert', 'logical expert'),
    ('nondivisible_physical', 'divide EP'),
    ('ep16', 'runtime EP8'),
    ('unknown_ep', 'source EP is unknown'),
    ('model_mismatch', 'model_name mismatch'),
])
def test_environment_rejects_malformed_or_foreign_artifacts(tmp_path, monkeypatch, problem, reason):
    path = write_artifact(tmp_path, name='lplb_decode_ep8_r32.pt')
    payload = torch.load(path, weights_only=True)
    if problem == 'missing_mass':
        payload.pop('physical_mass')
    elif problem == 'negative_mass':
        payload['physical_mass'][0, 0] = -1
    elif problem == 'nonfinite_mass':
        payload['physical_mass'][0, 0] = float('nan')
    elif problem == 'wrong_layers':
        for key in ('physical_to_logical_map', 'physical_mass'):
            payload[key] = payload[key][:-1]
    elif problem == 'missing_expert':
        payload['physical_to_logical_map'][:, 383] = 382
    elif problem == 'nondivisible_physical':
        for key in ('physical_to_logical_map', 'physical_mass'):
            payload[key] = payload[key][:, :-1]
    elif problem == 'ep16':
        payload['ep_size'] = 16
    elif problem == 'unknown_ep':
        payload.pop('ep_size')
    elif problem == 'model_mismatch':
        payload['model_name'] = '/models/other-checkpoint'
    torch.save(payload, path)
    monkeypatch.setenv(STATIC_PROBS_ENV, str(path))
    cfg = config()
    cfg.additional_config = {}
    with pytest.raises(ValueError, match=reason):
        runtime.read_options(cfg)
    assert not hasattr(cfg, runtime._ENV_IMPORT_ATTR)


@pytest.mark.parametrize('marker', [
    {'_hcu_dsv41_dspark_agrs': {'owner': 'hcu_dsv41_dspark_agrs_v1'}},
    {'_hcu_dsv41_pcp_dspark_draft': {'pcp_size': 8}},
])
@pytest.mark.parametrize('env_after', ['present', None, ''])
def test_draft_never_inherits_target_environment_or_cached_physical_slots(env_config, monkeypatch, marker, env_after):
    target, path = env_config
    target_artifact = runtime.load_lplb_artifact(target)
    draft = copy.copy(target)
    draft.model_config = copy.copy(target.model_config)
    draft.model_config.model = '/models/draft128'
    draft.additional_config = dict(marker, hcu_static_eplb=dict(
        static_probs_path=str(path), num_redundant_experts=32))
    assert getattr(draft, runtime._ENV_IMPORT_ATTR)[1] is target_artifact
    if env_after is None:
        monkeypatch.delenv(STATIC_PROBS_ENV)
    elif env_after == '':
        monkeypatch.setenv(STATIC_PROBS_ENV, '')
    monkeypatch.setattr(importer, 'load_static_lplb_artifact',
                        lambda *args, **kwargs: pytest.fail('Draft imported target artifact'))
    assert runtime.read_options(draft) is None
    assert not runtime.static_lplb_enabled(draft)
    assert runtime.moe_eplb_kwargs(draft, 'model.layers.0.ffn.experts') == {}
    with pytest.raises(runtime.StaticEplbError, match='requires static_probs_path'):
        runtime.load_lplb_artifact(draft)


@pytest.mark.parametrize('value', [None, ''])
def test_cached_target_cannot_silently_fall_back_when_environment_is_removed(env_config, monkeypatch, value):
    cfg, _ = env_config
    snapshot = runtime.load_lplb_artifact(cfg)
    if value is None:
        monkeypatch.delenv(STATIC_PROBS_ENV)
    else:
        monkeypatch.setenv(STATIC_PROBS_ENV, value)
    for resolve in (runtime.read_options, runtime.enabled, runtime.static_lplb_enabled,
                    runtime.load_lplb_artifact):
        with pytest.raises(runtime.StaticEplbError, match='changed; restart'):
            resolve(cfg)
    assert getattr(cfg, runtime._ENV_IMPORT_ATTR)[1] is snapshot


def test_cached_configuration_path_cannot_change(env_config, tmp_path, monkeypatch):
    cfg, _ = env_config
    runtime.load_lplb_artifact(cfg)
    replacement = write_artifact(tmp_path, name='another.pt')
    monkeypatch.setenv(STATIC_PROBS_ENV, str(replacement))
    with pytest.raises(runtime.StaticEplbError, match='changed; restart'):
        runtime.read_options(cfg)


def test_environment_only_publishes_owner_and_latches_path_in_compile_identity(publication, env_config, monkeypatch):
    from hcu_adapter.extensions import ExtensionCommitError

    activation, context, selected_workers, registry = publication
    _, path = env_config
    monkeypatch.setenv('VLLM_HCU_DSV41_PCP_ATTENTION', '0')
    assert activation.static_lplb_enabled()
    assert activation.policy_factor() == (False, False, 'static_lplb', str(path))
    activation.activate_extension(context)
    assert not selected_workers
    assert registry.models[activation._ARCH].module_name == activation._PLUGIN[0]
    assert activation._state['static_lplb_path'] == str(path)
    assert activation.policy_factor() == (False, False, 'static_lplb', str(path))
    activation.check_health()
    monkeypatch.setenv(STATIC_PROBS_ENV, str(path.with_name('another.pt')))
    with pytest.raises(ExtensionCommitError, match='restart'):
        activation.check_health()
    monkeypatch.setenv(STATIC_PROBS_ENV, str(path))
    with pytest.raises(ExtensionCommitError, match='restart'):
        activation.check_health()
