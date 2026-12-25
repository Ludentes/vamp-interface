"""Model-free tests for the ACE cover-control node (comfyui/custom_nodes/ace_cover_control).

Run: uv run --no-project --with torch --with pytest python -m pytest tests/ace_cover -q
"""
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
PKG = REPO / "comfyui/custom_nodes/ace_cover_control"


def _load_core():
    spec = importlib.util.spec_from_file_location("ace_cover_core_under_test", PKG / "cover_core.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


core = _load_core()


def _load_driver():
    spec = importlib.util.spec_from_file_location("ace_cover_driver_under_test",
                                                  REPO / "exp_output/ace_cover/scripts/run_cover.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


driver = _load_driver()


def silence(length, device="cpu"):
    """Stand-in for get_silence_latent: [1,64,length], a recognisable constant (7.0) plus a ramp head."""
    s = torch.full((1, 64, length), 7.0, device=device)
    s[..., :3] = 9.0
    return s


def shift_sigmas(steps=8, shift=3.0):
    t = torch.linspace(1, 0, steps + 1, dtype=torch.float64)
    return shift * t / (1 + (shift - 1) * t)


# ------------------------------------------------------------------ schedule
@pytest.mark.parametrize("n,s,k", [(8, 1.0, 8), (8, 0.5, 4), (8, 0.3, 2), (8, 0.0, 0), (8, 0.99, 7), (5, 0.5, 2)])
def test_cover_steps_matches_upstream_int_floor(n, s, k):
    assert core.cover_steps(n, s) == k


@pytest.mark.parametrize("strength", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_cover_active_is_a_prefix_of_the_schedule(strength):
    sig = shift_sigmas()
    flags = [core.cover_active(float(sig[i]), sig, strength) for i in range(8)]
    k = core.cover_steps(8, strength)
    assert flags == [True] * k + [False] * (8 - k)


def test_step_index_tolerates_float32_sigma_and_truncated_schedule():
    sig = shift_sigmas()[3:]  # KSamplerAdvanced start_at_step=3: the schedule the sampler sees is shorter
    for i in range(len(sig) - 1):
        assert core.step_index(float(sig[i].float()), sig) == i
    # upstream recomputes cover_steps on the truncated schedule
    assert [core.cover_active(float(sig[i]), sig, 0.5) for i in range(5)] == [True, True, False, False, False]


def test_noise_start_step():
    sig = shift_sigmas()
    assert core.noise_start_step(sig, 0.0) == 0
    k = core.noise_start_step(sig, 0.3)  # nearest sigma to 0.7
    assert abs(float(sig[k]) - 0.7) == min(abs(float(s) - 0.7) for s in sig[:-1])
    assert core.noise_start_step(sig, 1.0) == 7  # nearest to 0 among start sigmas = last step


def test_noise_start_step_tie_matches_upstream_and_driver():
    # review finding 6: at c=0.6, 1-c=0.4 is equidistant from sigma 0.5 and 0.3; upstream (python floats) picks 0.5
    up = [1.0, 0.9545454545454546, 0.9, 0.8333333333333334, 0.75, 0.6428571428571429, 0.5, 0.3]
    for c in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        want = up.index(min(up, key=lambda x: abs(x - (1 - c))))
        assert core.noise_start_step(shift_sigmas().float(), c) == want, c
        assert core.noise_start_step(shift_sigmas(), c) == want, c
        assert driver.noise_start_step(c) == want, c


# ------------------------------------------------------------------ latents
def test_timbre_none_is_silence_750():
    t = core.timbre_latent(None, "3x10s", silence(3000))
    assert t.shape == (1, 64, 750) and torch.equal(t, silence(3000)[..., :750])


def test_timbre_3x10s_takes_centre_of_each_third():
    ref = torch.arange(3000, dtype=torch.float32).view(1, 1, -1).repeat(1, 64, 1)
    t = core.timbre_latent(ref, "3x10s", silence(3000))
    assert t.shape == (1, 64, 750)
    starts = [int(t[0, 0, k * 250].item()) for k in range(3)]
    assert starts == [375, 1375, 2375]
    assert torch.equal(t[0, 0, :250], torch.arange(375, 625, dtype=torch.float32))


def test_timbre_short_reference_is_loop_padded():
    ref = torch.arange(100, dtype=torch.float32).view(1, 1, -1).repeat(1, 64, 1)
    t = core.timbre_latent(ref, "first_30s", silence(3000))
    assert t.shape == (1, 64, 750)
    assert torch.equal(t[0, 0, 100:200], ref[0, 0])


def test_timbre_uses_first_batch_item_and_rejects_unknown_crop():
    ref = torch.randn(2, 64, 1000)
    assert torch.equal(core.timbre_latent(ref, "first_30s", silence(1000)), ref[:1, :, :750])
    with pytest.raises(ValueError):
        core.timbre_latent(ref, "middle", silence(1000))


def test_timbre_full_crop_and_empty_reference():
    ref = torch.randn(1, 64, 1234)
    assert torch.equal(core.timbre_latent(ref, "full", silence(10)), ref)
    with pytest.raises(ValueError):
        core.timbre_latent(torch.zeros(1, 64, 0), "3x10s", silence(800))


def test_pad_with_crops_and_pads():
    x = torch.zeros(2, 64, 10)
    assert core.pad_with(x, 4, silence(20)).shape == (2, 64, 4)
    y = core.pad_with(x, 13, silence(20))
    assert y.shape == (2, 64, 13) and torch.all(y[..., 10:] == 7.0) and torch.all(y[..., :10] == 0)


# ------------------------------------------------------------------ patched prepare_condition with a stub model
class StubDM:
    """Records what the patched prepare_condition hands to the encoder and tokenizer."""

    def __init__(self):
        self.calls = {"tokenize": [], "encoder": []}
        dm = self

        class Quant:
            def get_output_from_indices(self, idx, dtype=None):
                return idx.to(dtype or torch.float32).unsqueeze(-1).repeat(1, 1, 8)  # [B,T5,8]

        class Tok:
            quantizer = Quant()

            def tokenize(self, x):  # x [B,T,64]
                dm.calls["tokenize"].append(x.clone())
                b, t, _ = x.shape
                assert t % 5 == 0, "must be padded to the pool window before tokenizing"
                idx = x.view(b, t // 5, 5, 64).mean(dim=(2, 3)).round().long()
                # quantized vectors carry the value; indices are deliberately garbage (bf16 index bug, see
                # cover_core.CoverState.hints): the node must not decode from them
                return Quant().get_output_from_indices(idx), torch.full_like(idx, -12345)

        self.tokenizer = Tok()

    def detokenizer(self, q):  # [B,T5,8] -> [B,T5*5,64]
        return q[..., :1].repeat_interleave(5, dim=1).repeat(1, 1, 64) + 100.0

    def encoder(self, text, text_mask, lyr, lyr_mask, refer, order):
        self.calls["encoder"].append((refer.clone(), order.clone()))
        return torch.zeros(text.shape[0], 3, 4), torch.ones(text.shape[0], 3)


def _call(prep, b=1, t=23):
    return prep(torch.zeros(b, 4, 16), None, torch.zeros(b, 5, 16), None,
                torch.full((b, t, 64), -5.0), None, torch.zeros(b, t, 64), torch.ones(b, t, 64),
                None, None, audio_codes=torch.zeros(b, 3, dtype=torch.long))


def test_prepare_condition_cover_uses_guide_hints_and_separate_timbre():
    guide = torch.full((1, 64, 20), 2.0)
    timbre = torch.full((1, 64, 750), 3.0)
    st = core.CoverState(guide=guide, timbre=timbre)
    dm = StubDM()
    prep = core.make_prepare_condition(dm, st, silence)
    _, _, ctx = _call(prep, b=2, t=23)
    # guide (20 frames) padded with silence to 25 (multiple of 5 >= 23) before tokenizing
    tok_in = dm.calls["tokenize"][0]
    assert tok_in.shape == (1, 25, 64)
    assert torch.all(tok_in[:, :20] == 2.0) and torch.all(tok_in[:, 20:] == 7.0)
    # context = [hints | chunk mask], hints cropped to t
    assert ctx.shape == (2, 23, 128)
    assert torch.all(ctx[:, :20, :64] == 102.0) and torch.all(ctx[:, 20:, :64] == 107.0)
    assert torch.all(ctx[..., 64:] == 1.0)
    # timbre: ours, not the refer_audio ComfyUI passed (-5); packed [B,750,64]
    refer, order = dm.calls["encoder"][0]
    assert refer.shape == (2, 750, 64) and torch.all(refer == 3.0)
    # one reference per batch item (review finding 1: zeros(B) routed every timbre to item 0)
    assert order.tolist() == [0, 1]


def test_prepare_condition_non_cover_uses_silence_source_and_keeps_timbre():
    st = core.CoverState(guide=torch.full((1, 64, 30), 2.0), timbre=torch.full((1, 64, 750), 3.0))
    dm = StubDM()
    prep = core.make_prepare_condition(dm, st, silence)
    st.cover = False
    _, _, ctx = _call(prep, t=30)
    assert torch.equal(ctx[0, :, :64], silence(30)[0].T)
    assert dm.calls["tokenize"] == []  # no guide work in text2music phase
    assert torch.all(dm.calls["encoder"][0][0] == 3.0)
    assert st.log == [False]


def test_hints_are_cached_per_length():
    st = core.CoverState(guide=torch.full((1, 64, 30), 2.0), timbre=torch.zeros(1, 64, 750))
    dm = StubDM()
    prep = core.make_prepare_condition(dm, st, silence)
    _call(prep, t=30)
    _call(prep, t=30)
    assert len(dm.calls["tokenize"]) == 1
    _call(prep, t=35)
    assert len(dm.calls["tokenize"]) == 2


def test_guide_longer_than_noise_is_cropped():
    st = core.CoverState(guide=torch.full((1, 64, 100), 2.0), timbre=torch.zeros(1, 64, 750))
    dm = StubDM()
    _, _, ctx = _call(core.make_prepare_condition(dm, st, silence), t=40)
    assert dm.calls["tokenize"][0].shape == (1, 40, 64) and ctx.shape == (1, 40, 128)


# ------------------------------------------------------------------ wrapper
def test_wrapper_switches_cover_by_step_and_passes_c_through():
    sig = shift_sigmas()
    st = core.CoverState(guide=torch.zeros(1, 64, 5), timbre=torch.zeros(1, 64, 750), strength=0.5)
    seen = []

    def apply_model(x, t, **c):
        seen.append((st.cover, c["marker"]))
        return x

    w = core.make_wrapper(st)
    for i in range(8):
        w(apply_model, {"input": torch.zeros(1), "timestep": torch.tensor([sig[i]], dtype=torch.float32),
                        "c": {"marker": i, "transformer_options": {"sample_sigmas": sig.float()}},
                        "cond_or_uncond": [0]})
    assert seen == [(i < 4, i) for i in range(8)]


def test_wrapper_chains_previous_wrapper():
    st = core.CoverState(guide=torch.zeros(1, 64, 5), timbre=torch.zeros(1, 64, 750), strength=1.0)
    hits = []

    def prev(apply_model, args):
        hits.append(st.cover)
        return apply_model(args["input"], args["timestep"], **args["c"])

    w = core.make_wrapper(st, prev)
    out = w(lambda x, t, **c: x + 1, {"input": torch.zeros(1), "timestep": torch.tensor([1.0]),
                                      "c": {"transformer_options": {"sample_sigmas": shift_sigmas()}}})
    assert hits == [True] and out.item() == 1.0


# ------------------------------------------------------------------ node argument handling (ComfyUI stubbed)
@pytest.fixture
def node_cls(monkeypatch):
    names = ["comfy", "comfy.ldm", "comfy.ldm.ace", "comfy.ldm.ace.ace_step15"]
    mods = {n: types.ModuleType(n) for n in names}
    mods["comfy.ldm.ace.ace_step15"].get_silence_latent = silence
    for n, m in mods.items():
        monkeypatch.setitem(sys.modules, n, m)
    spec = importlib.util.spec_from_file_location("ace_cover_control_under_test", PKG / "__init__.py",
                                                  submodule_search_locations=[str(PKG)])
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    return mod.AceStepCoverControl


class FakePatcher:
    def __init__(self):
        self.model_options = {}
        self.object_patches = {}
        self.dm = StubDM()

    def clone(self):
        c = FakePatcher()
        c.dm = self.dm
        c.model_options = dict(self.model_options)
        return c

    def get_model_object(self, name):
        assert name == "diffusion_model"
        return self.dm

    def add_object_patch(self, name, obj):
        self.object_patches[name] = obj

    def set_model_unet_function_wrapper(self, f):
        self.model_options["model_function_wrapper"] = f


def test_node_patches_a_clone_and_validates(node_cls):
    base = FakePatcher()
    guide = {"samples": torch.full((1, 64, 40), 2.0)}
    (m,) = node_cls().patch(base, guide, 0.5, "none", "3x10s")
    assert m is not base and base.object_patches == {} and "model_function_wrapper" not in base.model_options
    assert set(m.object_patches) == {"diffusion_model.prepare_condition"}
    assert "model_function_wrapper" in m.model_options
    with pytest.raises(ValueError):
        node_cls().patch(base, guide, 0.5, "reference", "3x10s")  # no timbre given
    with pytest.raises(ValueError):
        node_cls().patch(base, guide, 1.5, "none", "3x10s")
    with pytest.raises(ValueError):
        node_cls().patch(base, guide, 0.5, "bogus", "3x10s")


def test_node_timbre_modes_reach_the_encoder(node_cls):
    guide = {"samples": torch.full((1, 64, 800), 2.0)}
    voice = {"samples": torch.full((1, 64, 900), 4.0)}
    for mode, expect in [("none", 7.0), ("reference", 4.0), ("guide", 2.0)]:
        base = FakePatcher()
        (m,) = node_cls().patch(base, guide, 1.0, mode, "first_30s", timbre=voice)
        prep = m.object_patches["diffusion_model.prepare_condition"]
        _call(prep, t=40)
        refer = base.dm.calls["encoder"][-1][0]
        body = refer[:, 3:] if mode == "none" else refer  # silence stub has a 3-frame head
        assert torch.all(body == expect), mode


# ------------------------------------------------------------------ driver (no server)
def _args(**kw):
    base = dict(song="en", guide="a_synth", mode="node", strength=1.0, noise=0.0, timbre_mode="none",
                timbre_ref=None, timbre_crop="3x10s", caption="style")
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_driver_tags_are_unique_across_sweep_options(tmp_path):
    # review finding 3: crop and the reference's folder were not in the tag, so arms collided and were skipped
    r1, r2 = tmp_path / "a" / "v.flac", tmp_path / "b" / "v.flac"
    arms = [_args(), _args(timbre_mode="guide", timbre_crop="first_30s"), _args(timbre_mode="guide", timbre_crop="full"),
            _args(timbre_mode="reference", timbre_ref=str(r1)), _args(timbre_mode="reference", timbre_ref=str(r2)),
            _args(timbre_mode="guide"), _args(strength=0.5), _args(noise=0.3), _args(caption="low"),
            _args(mode="stock"), _args(guide="b_chiaki")]
    tags = [driver.make_tag(a, 1) for a in arms]
    # with timbre_mode none the crop has no effect, so it may (and does) share the tag
    assert driver.make_tag(_args(timbre_crop="full"), 1) == driver.make_tag(_args(), 1)
    assert len(set(tags)) == len(tags), tags
    assert driver.staged_name(r1) != driver.staged_name(r2)


def test_driver_reads_saved_filename_from_history():
    # review finding 2: SaveAudio may write _00002 when _00001 exists; trust the history, not the guess
    hist = {"outputs": {"8": {"audio": [{"filename": "x_00002_.flac", "subfolder": "takes", "type": "output"}]}}}
    assert driver.saved_audio(hist).endswith("audio/takes/x_00002_.flac")


# ------------------------------------------------------------------ ComfyUI's real forward reaches the patch
COMFY_ACE = Path("/home/newub/w/ComfyUI/comfy/ldm/ace/ace_step15.py")


@pytest.mark.skipif(not COMFY_ACE.exists(), reason="local ComfyUI checkout not present")
def test_comfy_forward_reaches_instance_patch():
    """From the review's repro_forward_reaches_patch.py: run the real forward() source on a stub module whose
    prepare_condition is an instance attribute (as ModelPatcher.patch_model sets it)."""
    import ast
    import textwrap
    src = COMFY_ACE.read_text()
    ns = {"torch": torch}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ClassDef) and node.name == "AceStepConditionGenerationModel":
            for f in node.body:
                if isinstance(f, ast.FunctionDef) and f.name == "forward":
                    exec(textwrap.dedent(ast.get_source_segment(src, f)), ns)

    class Dm(StubDM):
        def prepare_condition(self, *a, **k):
            raise AssertionError("class method reached: object patch not effective")

        def decoder(self, **kw):
            self.ctx = kw["context_latents"]
            return kw["hidden_states"]

    dm = Dm()
    st = core.CoverState(guide=torch.full((1, 64, 50), 3.0), timbre=torch.full((1, 64, 750), 4.0))
    setattr(dm, "prepare_condition", core.make_prepare_condition(dm, st, silence))
    ns["forward"](dm, torch.zeros(1, 64, 50), torch.tensor([1.0]), torch.zeros(1, 5, 16),
                  lyric_embed=torch.zeros(1, 7, 16), refer_audio=torch.full((1, 64, 50), -9.0), audio_codes=None,
                  is_covers=False, transformer_options={}, control=None)
    assert st.log == [True]
    assert dm.ctx.shape == (1, 50, 128) and torch.all(dm.ctx[..., :64] == 103.0)
    assert torch.all(dm.calls["encoder"][0][0] == 4.0)


def test_bf16_fsq_index_roundtrip_is_lossy_so_node_uses_quantized():
    """Root cause of the 2026-12-20 smoke failure (node takes had no vocal line): ComfyUI's FSQ.codes_to_indices
    (comfy/ldm/ace/ace_step15.py) computes sum(code_level * basis) in the model dtype. Same formula here."""
    levels = torch.tensor([8, 8, 8, 5, 5, 5])
    basis = torch.cumprod(torch.tensor([1, 8, 8, 8, 5, 5]), 0)
    idx = torch.arange(0, 64000, 7)
    codes = ((idx.unsqueeze(-1) // basis) % levels).float() * (2.0 / (levels.float() - 1)) - 1.0

    def to_idx(z, dtype):
        zn = (z.to(dtype) + 1.0) / (2.0 / (levels.to(dtype) - 1))
        return (zn * basis.to(dtype)).sum(-1).round().long()

    assert torch.equal(to_idx(codes, torch.float32), idx)
    assert (to_idx(codes, torch.bfloat16) != idx).float().mean() > 0.5
    # and the node never decodes from indices: the stub returns garbage indices, hints still match the guide
    st = core.CoverState(guide=torch.full((1, 64, 10), 2.0), timbre=torch.zeros(1, 64, 750))
    _, _, ctx = _call(core.make_prepare_condition(StubDM(), st, silence), t=10)
    assert torch.all(ctx[..., :64] == 102.0)


# ------------------------------------------------------------------ encoder jitter (repeatable covers)
class _FakeAE:
    """Like ComfyUI's AudioOobleckVAE: encode samples around the mean unless sample_latent is off."""
    sample_latent = True

    def encode(self, x):
        return x + 0.1 * torch.randn_like(x) if self.sample_latent else x


def test_jitter_off_returns_the_mean_and_restores_the_model():
    ae, x = _FakeAE(), torch.arange(6.0)
    with core.encoder_jitter(ae, "off", 0):
        assert torch.equal(ae.encode(x), x)
    assert ae.sample_latent is True


def test_jitter_seeded_repeats_and_differs_by_seed():
    ae, x, got = _FakeAE(), torch.zeros(6), []
    for s in (1, 1, 2):
        with core.encoder_jitter(ae, "seeded", s):
            got.append(ae.encode(x))
    assert torch.equal(got[0], got[1]) and not torch.equal(got[0], got[2])


def test_jitter_leaves_the_global_random_state_alone():
    ae = _FakeAE()
    torch.manual_seed(5); want = torch.rand(3)
    torch.manual_seed(5)
    with core.encoder_jitter(ae, "seeded", 1):
        ae.encode(torch.zeros(4))
    assert torch.equal(torch.rand(3), want)


def test_jitter_restores_after_an_error_and_refuses_what_it_cannot_control():
    ae = _FakeAE()
    with pytest.raises(RuntimeError):
        with core.encoder_jitter(ae, "off", 0):
            raise RuntimeError
    assert ae.sample_latent is True
    with pytest.raises(ValueError):
        with core.encoder_jitter(ae, "maybe", 0):
            pass
    with pytest.raises(ValueError):
        with core.encoder_jitter(object(), "off", 0):
            pass


# ------------------------------------------------------------------ rounding of the guide's codes
class Quantizer:
    """ComfyUI's FSQ rounding for one 8-level slot: a second tanh, so the outer levels cannot appear."""
    _levels = torch.tensor([8])

    def bound(self, z):
        return 2 / 7 * (7 * (torch.tanh(z) + 1) / 2 + .5).floor() - 1


def _tokenizer(layers=1):
    return types.SimpleNamespace(quantizer=types.SimpleNamespace(layers=[Quantizer() for _ in range(layers)]))


def test_authors_rounding_reaches_the_outer_levels_and_is_put_back():
    tok, z = _tokenizer(), torch.tensor([-1.0, -0.02, 0.0, 0.5, 1.0])
    q = tok.quantizer.layers[0]
    level = lambda: ((q.bound(z) + 1) * 3.5).round().int().tolist()
    before = level()
    assert 0 not in before and 7 not in before
    with core.code_rounding(tok, "authors"):
        assert level() == [0, 3, 4, 5, 7]
    assert level() == before
    with pytest.raises(RuntimeError), core.code_rounding(tok, "authors"):
        raise RuntimeError
    assert level() == before


def test_comfyui_rounding_touches_nothing_and_unknown_names_are_refused():
    with core.code_rounding(object(), "comfyui"):   # not even looked at
        pass
    with pytest.raises(ValueError, match="rounding"), core.code_rounding(_tokenizer(), "clip"):
        pass
    with pytest.raises(ValueError, match="layers"), core.code_rounding(_tokenizer(2), "authors"):
        pass


@pytest.mark.parametrize("rounding", ["comfyui", "authors"])
def test_the_state_rounds_the_guide_as_asked(rounding):
    dm = StubDM()
    dm.tokenizer.quantizer = _tokenizer().quantizer
    q, seen, real = dm.tokenizer.quantizer.layers[0], [], dm.tokenizer.tokenize
    dm.tokenizer.tokenize = lambda x: (seen.append(float(q.bound(torch.tensor([1.0])))), real(x))[1]
    state = core.CoverState(guide=torch.zeros(1, 64, 10), timbre=torch.zeros(1, 64, 750), rounding=rounding)
    state.hints(dm, 10, silence, "cpu", torch.float32)
    assert seen == [pytest.approx(1.0 if rounding == "authors" else 5 / 7)]


def test_driver_leaves_the_stock_workflow_alone_unless_asked():
    src = (REPO / "exp_output/fundamentals_acceptance/scripts/run_cover.py").read_text()
    assert '"--rounding", choices=["comfyui", "authors"], default="comfyui"' in src
