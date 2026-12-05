//! Exercise the primitive filters (`OnePole`, `OneZero`, `Integrator`, `LeakDC`, `TwoPole`,
//! `TwoZero`, `Decay`, `Decay2`), the resonant biquads (`RLPF`, `RHPF`, `BPF`, `BRF`, `Resonz`,
//! `Ringz`) and the fixed-coefficient/delay filters (`LPZ1`, `HPZ1`, `LPZ2`, `HPZ2`, `BPZ2`, `BRZ2`,
//! `Slope`, `Delay1`, `Delay2`, `Slew`, `APF`) through the engine: each is checked for the frequency
//! emphasis or time-domain shape scsynth's kernel produces.

use plyphon::{
    AddAction, InputRef, Options, Param, ROOT_GROUP_ID, Rate, SynthDef, UnitSpec, engine,
};

const SR: f32 = 48_000.0;

fn goertzel(samples: &[f32], freq: f32) -> f32 {
    let n = samples.len();
    let k = (0.5 + n as f32 * freq / SR).floor();
    let w = 2.0 * std::f32::consts::PI * k / n as f32;
    let coeff = 2.0 * w.cos();
    let (mut s1, mut s2) = (0.0f32, 0.0f32);
    for &x in samples {
        let s = x + coeff * s1 - s2;
        s2 = s1;
        s1 = s;
    }
    (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0).sqrt() / n as f32
}

fn render(world: &mut plyphon::World, frames: usize) -> Vec<f32> {
    let sizes = [64usize, 100, 128, 480, 512, 333];
    let mut out = Vec::with_capacity(frames + 512);
    let mut buf = Vec::new();
    let mut i = 0;
    while out.len() < frames {
        buf.clear();
        buf.resize(sizes[i % sizes.len()], 0.0);
        i += 1;
        world.fill(&mut buf, 1);
        out.extend_from_slice(&buf);
    }
    out.truncate(frames);
    out
}

/// Play `units` (the last of which must be an `Out`) and render, skipping the start-up transient.
fn run(units: Vec<UnitSpec>) -> Vec<f32> {
    let (mut controller, _nrt, mut world) = engine(Options {
        sample_rate: SR as f64,
        output_channels: 1,
        ..Options::default()
    });
    controller.add_synthdef(SynthDef {
        name: "t".to_string(),
        params: vec![],
        units,
    });
    controller
        .synth_new("t", ROOT_GROUP_ID, AddAction::Tail)
        .expect("synth_new");
    let _ = render(&mut world, SR as usize / 20);
    render(&mut world, SR as usize / 5)
}

fn sin(freq: f32) -> UnitSpec {
    UnitSpec::new(
        "SinOsc",
        Rate::Audio,
        vec![InputRef::Constant(freq), InputRef::Constant(0.0)],
        1,
    )
}

fn out(unit: u32) -> UnitSpec {
    UnitSpec::new(
        "Out",
        Rate::Audio,
        vec![InputRef::Constant(0.0), InputRef::Unit { unit, output: 0 }],
        0,
    )
}

/// `filter.ar((SinOsc.ar(200) + SinOsc.ar(4000)), ..extra) -> Out`. Unit 3 is the filter.
fn on_mix(filter: &str, extra: Vec<InputRef>) -> Vec<f32> {
    let mut inputs = vec![InputRef::Unit { unit: 2, output: 0 }];
    inputs.extend(extra);
    run(vec![
        sin(200.0),
        sin(4000.0),
        UnitSpec {
            name: "BinaryOpUGen".to_string(),
            rate: Rate::Audio,
            inputs: vec![
                InputRef::Unit { unit: 0, output: 0 },
                InputRef::Unit { unit: 1, output: 0 },
            ],
            num_outputs: 1,
            special_index: 0, // add
        },
        UnitSpec::new(filter, Rate::Audio, inputs, 1),
        out(3),
    ])
}

fn ratio(out: &[f32]) -> (f32, f32) {
    (goertzel(out, 200.0), goertzel(out, 4000.0))
}

/// `filter.ar((SinOsc.ar(f1) + SinOsc.ar(f2)), ..extra) -> Out`, returning `(|f1|, |f2|)`.
fn on_two(filter: &str, f1: f32, f2: f32, extra: Vec<InputRef>) -> (f32, f32) {
    let mut inputs = vec![InputRef::Unit { unit: 2, output: 0 }];
    inputs.extend(extra);
    let out = run(vec![
        sin(f1),
        sin(f2),
        UnitSpec {
            name: "BinaryOpUGen".to_string(),
            rate: Rate::Audio,
            inputs: vec![
                InputRef::Unit { unit: 0, output: 0 },
                InputRef::Unit { unit: 1, output: 0 },
            ],
            num_outputs: 1,
            special_index: 0,
        },
        UnitSpec::new(filter, Rate::Audio, inputs, 1),
        out(3),
    ]);
    assert!(
        out.iter().all(|s| s.is_finite()),
        "{filter} output not finite"
    );
    (goertzel(&out, f1), goertzel(&out, f2))
}

#[test]
fn one_pole_lowpasses_with_positive_coef() {
    let o = on_mix("OnePole", vec![InputRef::Constant(0.9)]);
    assert!(o.iter().all(|s| s.is_finite()));
    let (low, high) = ratio(&o);
    assert!(
        low > 4.0 * high,
        "OnePole(0.9) should favour 200: {low} vs {high}"
    );
}

#[test]
fn one_zero_highpasses_with_negative_coef() {
    let o = on_mix("OneZero", vec![InputRef::Constant(-0.5)]);
    assert!(o.iter().all(|s| s.is_finite()));
    let (low, high) = ratio(&o);
    assert!(
        high > 4.0 * low,
        "OneZero(-0.5) should favour 4000: {low} vs {high}"
    );
}

#[test]
fn integrator_boosts_lows() {
    let o = on_mix("Integrator", vec![InputRef::Constant(0.9)]);
    assert!(o.iter().all(|s| s.is_finite()));
    let (low, high) = ratio(&o);
    assert!(
        low > 4.0 * high,
        "Integrator(0.9) should favour 200: {low} vs {high}"
    );
}

#[test]
fn two_pole_resonates_at_its_centre() {
    let o = on_mix(
        "TwoPole",
        vec![InputRef::Constant(4000.0), InputRef::Constant(0.95)],
    );
    assert!(o.iter().all(|s| s.is_finite()));
    let (low, high) = ratio(&o);
    assert!(
        high > 4.0 * low,
        "TwoPole@4000 should favour 4000: {low} vs {high}"
    );
}

#[test]
fn two_zero_notches_its_centre() {
    let o = on_mix(
        "TwoZero",
        vec![InputRef::Constant(4000.0), InputRef::Constant(0.99)],
    );
    assert!(o.iter().all(|s| s.is_finite()));
    let (low, high) = ratio(&o);
    assert!(
        low > 4.0 * high,
        "TwoZero@4000 should notch 4000: {low} vs {high}"
    );
}

#[test]
fn leak_dc_removes_dc_but_keeps_the_tone() {
    // (SinOsc.ar(200) * 0.5 + 0.5) has a 0.5 DC offset; LeakDC should strip it while keeping 200 Hz.
    let out = run(vec![
        sin(200.0),
        // SinOsc * 0.5
        UnitSpec {
            name: "BinaryOpUGen".to_string(),
            rate: Rate::Audio,
            inputs: vec![
                InputRef::Unit { unit: 0, output: 0 },
                InputRef::Constant(0.5),
            ],
            num_outputs: 1,
            special_index: 2, // mul
        },
        // + 0.5 DC
        UnitSpec {
            name: "BinaryOpUGen".to_string(),
            rate: Rate::Audio,
            inputs: vec![
                InputRef::Unit { unit: 1, output: 0 },
                InputRef::Constant(0.5),
            ],
            num_outputs: 1,
            special_index: 0, // add
        },
        UnitSpec::new(
            "LeakDC",
            Rate::Audio,
            vec![
                InputRef::Unit { unit: 2, output: 0 },
                InputRef::Constant(0.995),
            ],
            1,
        ),
        out(3),
    ]);
    assert!(out.iter().all(|s| s.is_finite()));
    let mean = out.iter().sum::<f32>() / out.len() as f32;
    assert!(
        mean.abs() < 0.02,
        "LeakDC should remove the 0.5 DC offset, mean {mean}"
    );
    assert!(
        goertzel(&out, 200.0) > 0.1,
        "the 200 Hz tone should survive DC blocking"
    );
}

#[test]
fn decay_turns_impulses_into_one_sided_decays() {
    // Impulse.ar(50) -> Decay(0.05): a train of positive exponential decays, never negative.
    let out = run(vec![
        UnitSpec::new(
            "Impulse",
            Rate::Audio,
            vec![InputRef::Constant(50.0), InputRef::Constant(0.0)],
            1,
        ),
        UnitSpec::new(
            "Decay",
            Rate::Audio,
            vec![
                InputRef::Unit { unit: 0, output: 0 },
                InputRef::Constant(0.05),
            ],
            1,
        ),
        out(1),
    ]);
    assert!(out.iter().all(|s| s.is_finite()));
    assert!(
        out.iter().all(|&s| s >= -1e-6),
        "Decay of positive impulses stays non-negative"
    );
    let energy = out.iter().map(|s| s * s).sum::<f32>();
    assert!(energy > 0.1, "the decays should carry energy, got {energy}");
}

#[test]
fn decay2_shapes_a_smooth_attack_decay() {
    // Impulse.ar(20) -> Decay2(0.01, 0.2): each impulse becomes an attack-then-decay bump. The
    // attack smooths the onset, so the peak is well below the raw impulse's 1.0.
    let out = run(vec![
        UnitSpec::new(
            "Impulse",
            Rate::Audio,
            vec![InputRef::Constant(20.0), InputRef::Constant(0.0)],
            1,
        ),
        UnitSpec::new(
            "Decay2",
            Rate::Audio,
            vec![
                InputRef::Unit { unit: 0, output: 0 },
                InputRef::Constant(0.01),
                InputRef::Constant(0.2),
            ],
            1,
        ),
        out(1),
    ]);
    assert!(out.iter().all(|s| s.is_finite()));
    // The slow (decay) branch never falls below the fast (attack) branch, so the envelope is
    // non-negative; the difference-of-decays stays bounded well within unity-ish range.
    assert!(
        out.iter().all(|&s| s >= -1e-6),
        "the attack-decay envelope stays non-negative"
    );
    let peak = out.iter().fold(0.0f32, |m, &s| m.max(s));
    assert!(
        peak > 0.01 && peak < 1.5,
        "envelope peak should be audible and bounded, got {peak}"
    );
    let energy = out.iter().map(|s| s * s).sum::<f32>();
    assert!(
        energy > 0.01,
        "the envelope should carry energy, got {energy}"
    );
}

#[test]
fn rlpf_keeps_lows() {
    let o = on_mix(
        "RLPF",
        vec![InputRef::Constant(1000.0), InputRef::Constant(1.0)],
    );
    assert!(o.iter().all(|s| s.is_finite()));
    let (low, high) = ratio(&o);
    assert!(
        low > 4.0 * high,
        "RLPF@1000 should keep 200: {low} vs {high}"
    );
}

#[test]
fn rhpf_keeps_highs() {
    let o = on_mix(
        "RHPF",
        vec![InputRef::Constant(1000.0), InputRef::Constant(1.0)],
    );
    assert!(o.iter().all(|s| s.is_finite()));
    let (low, high) = ratio(&o);
    assert!(
        high > 4.0 * low,
        "RHPF@1000 should keep 4000: {low} vs {high}"
    );
}

#[test]
fn bpf_passes_its_band() {
    let o = on_mix(
        "BPF",
        vec![InputRef::Constant(4000.0), InputRef::Constant(1.0)],
    );
    assert!(o.iter().all(|s| s.is_finite()));
    let (low, high) = ratio(&o);
    assert!(
        high > 4.0 * low,
        "BPF@4000 should pass 4000, reject 200: {low} vs {high}"
    );
}

#[test]
fn brf_rejects_its_band() {
    let o = on_mix(
        "BRF",
        vec![InputRef::Constant(4000.0), InputRef::Constant(1.0)],
    );
    assert!(o.iter().all(|s| s.is_finite()));
    let (low, high) = ratio(&o);
    assert!(
        low > 4.0 * high,
        "BRF@4000 should reject 4000, keep 200: {low} vs {high}"
    );
}

#[test]
fn resonz_boosts_its_centre() {
    let o = on_mix(
        "Resonz",
        vec![InputRef::Constant(4000.0), InputRef::Constant(0.1)],
    );
    assert!(o.iter().all(|s| s.is_finite()));
    let (low, high) = ratio(&o);
    assert!(
        high > 4.0 * low,
        "Resonz@4000 should boost 4000: {low} vs {high}"
    );
}

#[test]
fn ringz_rings_at_its_frequency() {
    let o = on_mix(
        "Ringz",
        vec![InputRef::Constant(4000.0), InputRef::Constant(0.1)],
    );
    assert!(o.iter().all(|s| s.is_finite()));
    let (low, high) = ratio(&o);
    assert!(
        high > 4.0 * low,
        "Ringz@4000 should ring at 4000: {low} vs {high}"
    );
}

#[test]
fn lpz1_and_lpz2_favour_lows() {
    // These are gentle low-passes with the cutoff at Nyquist, so they only discriminate against a
    // near-Nyquist tone: 1 kHz survives, 22 kHz is attenuated.
    for f in ["LPZ1", "LPZ2"] {
        let (low, high) = on_two(f, 1000.0, 22_000.0, vec![]);
        assert!(
            low > 4.0 * high,
            "{f} should favour 1 kHz over 22 kHz: {low} vs {high}"
        );
    }
}

#[test]
fn hpz1_and_hpz2_favour_highs() {
    for f in ["HPZ1", "HPZ2"] {
        let o = on_mix(f, vec![]);
        assert!(o.iter().all(|s| s.is_finite()));
        let (low, high) = ratio(&o);
        assert!(high > 4.0 * low, "{f} should favour 4000: {low} vs {high}");
    }
}

#[test]
fn bpz2_favours_the_mid_band() {
    // BPZ2's `0.5*(x0 - x2)` has zeros at DC and Nyquist and a peak at SR/4, so of 200 vs 4000 it
    // strongly favours the higher tone.
    let o = on_mix("BPZ2", vec![]);
    assert!(o.iter().all(|s| s.is_finite()));
    let (low, high) = ratio(&o);
    assert!(high > 4.0 * low, "BPZ2 should favour 4000: {low} vs {high}");
}

#[test]
fn brz2_notches_quarter_nyquist() {
    // BRZ2's `0.5*(x0 + x2)` notches SR/4 (12 kHz at 48 kHz), so a 12 kHz tone is killed relative to
    // a 1 kHz tone.
    let out = run(vec![
        sin(1000.0),
        sin(12_000.0),
        UnitSpec {
            name: "BinaryOpUGen".to_string(),
            rate: Rate::Audio,
            inputs: vec![
                InputRef::Unit { unit: 0, output: 0 },
                InputRef::Unit { unit: 1, output: 0 },
            ],
            num_outputs: 1,
            special_index: 0,
        },
        UnitSpec::new(
            "BRZ2",
            Rate::Audio,
            vec![InputRef::Unit { unit: 2, output: 0 }],
            1,
        ),
        out(3),
    ]);
    assert!(out.iter().all(|s| s.is_finite()));
    let low = goertzel(&out, 1000.0);
    let high = goertzel(&out, 12_000.0);
    assert!(
        low > 4.0 * high,
        "BRZ2 should notch 12 kHz: {low} vs {high}"
    );
}

#[test]
fn slope_boosts_highs_like_a_differentiator() {
    // Slope is the sample-rate-scaled difference, so its gain rises with frequency: 4000 dominates.
    let o = on_mix("Slope", vec![]);
    assert!(o.iter().all(|s| s.is_finite()));
    let (low, high) = ratio(&o);
    assert!(high > 4.0 * low, "Slope should boost 4000: {low} vs {high}");
}

#[test]
fn delay1_and_delay2_pass_signal_transparently() {
    // A pure sample delay is magnitude-flat, so both tones survive unchanged.
    for f in ["Delay1", "Delay2"] {
        let o = on_mix(f, vec![]);
        assert!(o.iter().all(|s| s.is_finite()));
        let (low, high) = ratio(&o);
        assert!(
            low > 0.1 && high > 0.1,
            "{f} should pass both tones: {low}, {high}"
        );
    }
}

/// A unit, its two parameter values, its input codes, its constants and its expected bits.
type Row = (
    &'static str,
    [f32; 2],
    &'static str,
    &'static [f32],
    [u32; 20],
);

/// Samples 0, 1, 31 and 63 of blocks 0-3 at audio rate, then blocks 0-3 at control rate, from
/// scsynth compiled at ad64eee. Each input is coded: `s` the signal `(k % 7 - 3) / 10` at frame `k`
/// (`A2K` of it at control rate), `p` a control taking the second value from block 2, `c` the next
/// constant.
#[rustfmt::skip]
const SCSYNTH: [Row; 9] = [
    ("APF", [1000.0, 2000.0], "spc", &[0.9], [
        0xbe99999a, 0xbee2d0e5, 0x3f91ced5, 0xbf2dd0e7, 0xbf1c8f26, 0xbf8721d6, 0xbf143545,
        0x3eac02d0, 0x3eb01e5a, 0x3eb8bfd8, 0xbe3f0c2a, 0x3ed26a50, 0x3f4e6796, 0x3fc016dc,
        0x3f6bcb41, 0xbee849cb, 0xbe99999a, 0xbe4ccccd, 0xbdcccccd, 0x00000000,
    ]),
    ("Slew", [1000.0, 2000.0], "spc", &[500.0], [
        0xbe99999a, 0xbe8eeeef, 0x00000000, 0x3e066667, 0x3df77778, 0x3de22222, 0x3dcccccd,
        0x3df77778, 0x3de22222, 0x3dcccccd, 0x3e4ccccd, 0x3e577778, 0x3e4ccccd, 0x3e422222,
        0x3e777778, 0x3e4ccccd, 0xbe99999a, 0xbe4ccccd, 0xbdcccccd, 0x00000000,
    ]),
    ("Formlet", [1000.0, 2000.0], "spcc", &[0.005, 0.05], [
        0xbb7c6440, 0xbc77af6b, 0x3e067de9, 0x3dc84ec7, 0x3e087056, 0x3e23795d, 0xbe8060d3,
        0x3e07a319, 0x3dd61adc, 0x3d915eeb, 0x3e8d3f0e, 0x3dcea188, 0x3ca5f829, 0xbd7fce99,
        0xbe8ac5c2, 0x3e2a76b1, 0x3d6c3034, 0x3d6c42da, 0xbd80c2bc, 0xbd42368c,
    ]),
    ("MidEQ", [1000.0, 2000.0], "spcc", &[0.3, 6.0], [
        0xbea24513, 0xbe66e55f, 0xbaba1ef6, 0xbe927c2b, 0xbe482d59, 0xbdce5510, 0x3db8645d,
        0xbe4bdee1, 0xbdd7965f, 0xbbeea07a, 0x3e4ff19c, 0xbde87bc2, 0xbc8a7158, 0x3db5777f,
        0x3ea4c051, 0xbc8d1fb9, 0xbef0afb1, 0xbe4abece, 0xbd17397f, 0xc0e41688,
    ]),
    ("FOS", [0.5, 1.0], "spcc", &[0.25, 0.5], [
        0xbe99999a, 0xbea66667, 0xbde4fd2e, 0x3d63605b, 0xbe16c728, 0xbe31c9fb, 0xbbc18307,
        0xbe16c728, 0xbe31c9fb, 0xbde6c728, 0x3e340b4a, 0xbe913f4c, 0xbe2bbde2, 0x3c843baa,
        0x3eeeddbc, 0xbe2bbde2, 0xbe99999a, 0xbea66667, 0xbed66667, 0xbe700000,
    ]),
    ("FOS", [0.0, 0.0], "ssss", &[], [
        0x3e1cac09, 0x3d96bb99, 0x00000000, 0x3c57492a, 0x3dd8340a, 0x3ca8f2d3, 0x3c23d70b,
        0x3dd8340a, 0x3ca8f2d3, 0x00000000, 0x3d83126f, 0x3ca8f2d3, 0x00000000, 0x3c23d70b,
        0x3e3404eb, 0x00000000, 0x3e1cac09, 0x3d96bb99, 0x3cc66906, 0x00000000,
    ]),
    ("SOS", [0.5, 1.0], "spcccc", &[0.25, 0.125, 0.5, -0.25], [
        0xbe99999a, 0xbea66667, 0xbe003b43, 0x3d54351a, 0xbe3cae6a, 0xbe786754, 0x3d118a68,
        0xbe3cae6a, 0xbe786754, 0xbe003b43, 0x3e76d5ee, 0xbebc514b, 0xbe0f0bdc, 0x3de078a3,
        0x3efc23f1, 0xbe0f0bdc, 0xbe99999a, 0xbea66667, 0xbe9ccccd, 0xbda00000,
    ]),
    ("SOS", [0.0, 0.0], "ssssss", &[], [
        0x3e1cac09, 0x3df9096c, 0x00000000, 0xbd1f9c85, 0x3d5e74b0, 0x3d8f4d49, 0x3bcf6ac2,
        0x3d5e74b0, 0x3d8f4d49, 0x00000000, 0x3d816e9b, 0x3d8f4d49, 0x00000000, 0x3bcf6ac2,
        0x3e5a5b34, 0x00000000, 0x3e1cac09, 0x3df9096c, 0x3d1a804a, 0x00000000,
    ]),
    ("MoogFF", [5.0, 2.0], "scpc", &[1000.0, 0.0], [
        0xb8193e8d, 0xb921a117, 0x3b7004b9, 0xbc7ffc8c, 0xbc841b11, 0xbc858463, 0x3c44d8d8,
        0x3b6876e4, 0x3bb8a976, 0x3bfa7fbf, 0xbc68364e, 0x3c370b63, 0x3c30a252, 0x3c27c7f8,
        0xbba7314f, 0x3af6d9c9, 0xbd9df4ed, 0xbd6885a5, 0xba719688, 0xbc9fae43,
    ]),
];

#[test]
fn filters_match_scsynth() {
    let (u, c) = (
        |unit| InputRef::Unit { unit, output: 0 },
        InputRef::Constant,
    );
    for (name, [from, to], code, consts, expected) in SCSYNTH {
        let ins = |sig| {
            let mut consts = consts.iter().copied();
            let input = |k| match k {
                's' => u(sig),
                'p' => InputRef::Param(0),
                _ => c(consts.next().unwrap()),
            };
            code.chars().map(input).collect::<Vec<_>>()
        };
        let (mut controller, _nrt, mut world) = engine(Options {
            input_channels: 1,
            ..Options::default()
        });
        let units = vec![
            UnitSpec::new("In", Rate::Audio, vec![c(2.0)], 1),
            UnitSpec::new("A2K", Rate::Control, vec![u(0)], 1),
            UnitSpec::new(name, Rate::Audio, ins(0), 1),
            UnitSpec::new(name, Rate::Control, ins(1), 1),
            UnitSpec::new("DC", Rate::Audio, vec![u(3)], 1),
            UnitSpec::new("Out", Rate::Audio, vec![c(0.0), u(2), u(4)], 0),
        ];
        let params = vec![plyphon::Param::control("p", from)];
        controller.add_synthdef(SynthDef {
            name: "f".to_string(),
            params,
            units,
        });
        let node = controller
            .synth_new("f", ROOT_GROUP_ID, AddAction::Tail)
            .unwrap();
        let (mut ar, mut kr) = (vec![], vec![]);
        for b in 0..4 {
            if b == 2 {
                controller.set_control(node, 0, to).unwrap();
            }
            let input: Vec<f32> = (0..64)
                .map(|j| (((b * 64 + j) % 7) as f32 - 3.0) / 10.0)
                .collect();
            let mut out = [0.0f32; 128];
            world.fill_duplex(&mut out, 2, &input, 1);
            ar.extend([0, 1, 31, 63].map(|i| out[2 * i].to_bits()));
            kr.push(out[1].to_bits());
        }
        assert_eq!([ar, kr].concat(), expected, "{name} {code}");
    }
}

/// `HPZ1.kr(Line.kr(0, 750, 1))`: a control-rate filter reads a control-rate input once per block,
/// as in the `HPZ1.kr(A2K.kr(trigger))` Oceanode samplers detect triggers with, so a line rising by
/// 1 a block reads as 0.5 (scsynth's `HPZ1_next` for one sample).
#[test]
fn hpz1_kr_reads_a_control_rate_input() {
    let line = [0.0, 750.0, 1.0, 0.0].map(InputRef::Constant).to_vec();
    let unit =
        |name, rate, unit| UnitSpec::new(name, rate, vec![InputRef::Unit { unit, output: 0 }], 1);
    let (hpz1, dc) = (unit("HPZ1", Rate::Control, 0), unit("DC", Rate::Audio, 1));
    let mut units = vec![
        UnitSpec::new("Line", Rate::Control, line, 1),
        hpz1,
        dc,
        out(2),
    ];
    assert!(run(units.clone()).iter().all(|&s| s == 0.5));
    // `FOS.kr(x, 1, -1, 0)` differences it to 1 (compiled scsynth's `FOS_next_1`).
    units[1].name = "FOS".to_string();
    units[1]
        .inputs
        .extend([1.0, -1.0, 0.0].map(InputRef::Constant));
    assert!(run(units).iter().all(|&s| s == 1.0));
}

/// Samples 0, 1, 31 and 63 of blocks 0-3 at audio rate, then blocks 0-3 at control rate, from compiled
/// scsynth: the input is `(k % 7 - 3) / 10` at frame `k` (`A2K` of it at control rate), `freq` 1000
/// then 2000 from block 2, which the audio-rate filters ramp their coefficients to across the block.
#[rustfmt::skip]
const RESONANT: [(&str, f32, [u32; 20]); 6] = [
    ("RLPF", 0.3, [
        0xbbcbebd7, 0xbc7e1076, 0x3d2772cc, 0xbcb67b57, 0xbc9578e4, 0xbc8eb82e, 0xba2f0475,
        0x3c2336d4, 0x3c1394bc, 0x3bcd28e7, 0xbc21b1e4, 0x3c34bfeb, 0xbb1004f4, 0xbc6a027e,
        0xbbebe2df, 0xbad7ecce, 0xbe1ba6c4, 0xbe45cb61, 0x3d1a3015, 0xbcb43850,
    ]),
    ("RHPF", 0.3, [
        0xbe8db3e1, 0xbe22b366, 0xbd219abe, 0xbe9557ff, 0xbe3ec2c7, 0xbda794a0, 0x3de2ac24,
        0xbe57ef49, 0xbdd468ad, 0x3a8a697a, 0x3e563552, 0xbdced441, 0x3c806430, 0x3dfadadd,
        0x3e922e6b, 0x3c9d4137, 0x3cbb9fe5, 0xbc111ec2, 0x3daf07b9, 0xbe848ca5,
    ]),
    ("BPF", 0.3, [
        0xbc8b609c, 0xbcd1c2fb, 0xbabb01c5, 0x3c64c356, 0x3b94a2c2, 0xba4510a9, 0xbc240a73,
        0x3a6f0e40, 0xbbad6b71, 0xbbefc345, 0x3b4a28f4, 0xbc5e8588, 0xbc8b1a0d, 0xbc3b8dec,
        0x3cb344d8, 0xbc8dcbb2, 0xbe2f006c, 0x3b042011, 0xc0e0bc88, 0x418da344,
    ]),
    ("BRF", 0.3, [
        0xbe90e390, 0xbe32946e, 0x3abb01c5, 0xbea0bfb5, 0xbe5171e3, 0xbdcb42ac, 0x3de14e1b,
        0xbe4dbbdb, 0xbdc1f616, 0x3befc345, 0x3e49a429, 0xbdb0fc1c, 0x3c8b1a0d, 0x3de43e8a,
        0x3e8e654c, 0x3c8dcbb2, 0xbe0432c8, 0xbe4edd4d, 0x40dd8954, 0xc18da344,
    ]),
    ("Resonz", 0.3, [
        0xbc8ca5b3, 0xbcd38211, 0xbb35024d, 0x3c79e6cb, 0x3bb6fac7, 0x38aba810, 0xbc222f50,
        0x38f201ad, 0xbbca62c4, 0xbc06c8eb, 0x3b3d3add, 0xbc6ea627, 0xbc93772b, 0xbc4885d5,
        0x3cb83f99, 0xbc90c7e2, 0xbdfb8086, 0x3d91a35a, 0x3dbde08e, 0xbebe24aa,
    ]),
    ("Ringz", 0.05, [
        0xbee4a5cb, 0xbf2f0f39, 0x3e004e14, 0x3f0b03a1, 0x3eb3a115, 0x3e81ed64, 0xbf30b944,
        0x3e7f47e7, 0x3d18433b, 0xbd984e40, 0x3f1407d5, 0x3c98b038, 0xbe425e44, 0xbe917e40,
        0xbe824c42, 0x3dd73db3, 0xbcdfd3d0, 0x3e3458ed, 0xbccdec9d, 0xbaa8b526,
    ]),
];

#[test]
fn resonant_filters_match_scsynth() {
    let (u, c) = (
        |unit| InputRef::Unit { unit, output: 0 },
        InputRef::Constant,
    );
    for (name, param, expected) in RESONANT {
        let (mut controller, _nrt, mut world) = engine(Options {
            input_channels: 1,
            ..Options::default()
        });
        let units = vec![
            UnitSpec::new("In", Rate::Audio, vec![c(2.0)], 1),
            UnitSpec::new("A2K", Rate::Control, vec![u(0)], 1),
            UnitSpec::new(
                name,
                Rate::Audio,
                vec![u(0), InputRef::Param(0), c(param)],
                1,
            ),
            UnitSpec::new(
                name,
                Rate::Control,
                vec![u(1), InputRef::Param(0), c(param)],
                1,
            ),
            UnitSpec::new("DC", Rate::Audio, vec![u(3)], 1),
            UnitSpec::new("Out", Rate::Audio, vec![c(0.0), u(2), u(4)], 0),
        ];
        let params = vec![Param::control("freq", 1000.0)];
        controller.add_synthdef(SynthDef {
            name: "r".to_string(),
            params,
            units,
        });
        let node = controller
            .synth_new("r", ROOT_GROUP_ID, AddAction::Tail)
            .unwrap();
        let (mut ar, mut kr) = (vec![], vec![]);
        for b in 0..4 {
            if b == 2 {
                controller.set_control(node, 0, 2000.0).unwrap();
            }
            let input: Vec<f32> = (0..64)
                .map(|j| (((b * 64 + j) % 7) as f32 - 3.0) / 10.0)
                .collect();
            let mut out = [0.0f32; 128];
            world.fill_duplex(&mut out, 2, &input, 1);
            ar.extend([0, 1, 31, 63].map(|i| out[2 * i].to_bits()));
            kr.push(out[1].to_bits());
        }
        assert_eq!([ar, kr].concat(), expected, "{name}");
    }
}
