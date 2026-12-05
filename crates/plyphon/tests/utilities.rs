//! The utility units: Pan2 (equal-power stereo), MulAdd (scale/offset), Lag (smoothing), and
//! Amplitude (envelope following).

use plyphon::{
    AddAction, InputRef, Options, Param, ROOT_GROUP_ID, Rate, SynthDef, UnitSpec, World, engine,
};

const SR: f32 = 48_000.0;

fn engine_with(def: SynthDef, channels: usize) -> World {
    let (mut controller, _nrt, world) = engine(Options {
        sample_rate: SR as f64,
        output_channels: channels,
        ..Options::default()
    });
    controller.add_synthdef(def);
    controller
        .synth_new("test", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    world
}

fn render(world: &mut World, frames: usize, channels: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; frames * channels];
    world.fill(&mut out, channels);
    out
}

fn rms(samples: &[f32]) -> f32 {
    (samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt()
}

fn unit(name: &str, inputs: Vec<InputRef>, outputs: usize) -> UnitSpec {
    UnitSpec::new(name, Rate::Audio, inputs, outputs)
}

#[test]
fn lag_seeds_to_its_input_on_the_first_block() {
    // Lag.ar(in, 1.0): a one-second smoother whose `in` is a parameter *set at runtime* to 5.0 - not
    // a build-time constant. Only a first-block `init` that reads the live input can start the output
    // at 5; without it the smoother ramps up from zero, an audible onset glitch.
    let def = SynthDef {
        name: "test".to_string(),
        params: vec![Param::control("in", 0.0)],
        units: vec![
            unit("Lag", vec![InputRef::Param(0), InputRef::Constant(1.0)], 1),
            unit(
                "Out",
                vec![
                    InputRef::Constant(0.0),
                    InputRef::Unit { unit: 0, output: 0 },
                ],
                0,
            ),
        ],
    };
    let (mut controller, _nrt, mut world) = engine(Options {
        sample_rate: SR as f64,
        output_channels: 1,
        ..Options::default()
    });
    controller.add_synthdef(def);
    let node = controller
        .synth_new("test", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    controller.set_control(node, 0, 5.0).unwrap();
    // The very first block must already sit at the input value, not ramp from zero.
    let first = render(&mut world, 64, 1);
    assert!(
        first.iter().all(|&s| (s - 5.0).abs() < 0.01),
        "Lag should start seeded at its input (5.0); first sample was {}",
        first[0]
    );
}

#[test]
fn pan2_places_a_signal_in_the_stereo_field() {
    // Saw.ar(220) -> Pan2(in, pos = -1, level = 1) -> Out.ar(0, [left, right]).
    let def = SynthDef {
        name: "test".to_string(),
        params: vec![],
        units: vec![
            unit("Saw", vec![InputRef::Constant(220.0)], 1),
            unit(
                "Pan2",
                vec![
                    InputRef::Unit { unit: 0, output: 0 },
                    InputRef::Constant(-1.0), // hard left
                    InputRef::Constant(1.0),
                ],
                2,
            ),
            unit(
                "Out",
                vec![
                    InputRef::Constant(0.0),
                    InputRef::Unit { unit: 1, output: 0 },
                    InputRef::Unit { unit: 1, output: 1 },
                ],
                0,
            ),
        ],
    };
    let mut world = engine_with(def, 2);
    let out = render(&mut world, SR as usize / 8, 2);
    let left: Vec<f32> = out.iter().step_by(2).copied().collect();
    let right: Vec<f32> = out.iter().skip(1).step_by(2).copied().collect();
    assert!(
        rms(&left) > 0.1,
        "panned-left signal should be in the left channel"
    );
    assert!(
        rms(&right) < 0.01 * rms(&left),
        "panned-left signal should be near-silent on the right"
    );
}

#[test]
fn mul_add_scales_and_offsets() {
    // MulAdd(SinOsc, mul = 0, add = 0.3): the oscillator is zeroed and offset to a constant 0.3.
    let def = SynthDef {
        name: "test".to_string(),
        params: vec![],
        units: vec![
            unit(
                "SinOsc",
                vec![InputRef::Constant(440.0), InputRef::Constant(0.0)],
                1,
            ),
            unit(
                "MulAdd",
                vec![
                    InputRef::Unit { unit: 0, output: 0 },
                    InputRef::Constant(0.0),
                    InputRef::Constant(0.3),
                ],
                1,
            ),
            unit(
                "Out",
                vec![
                    InputRef::Constant(0.0),
                    InputRef::Unit { unit: 1, output: 0 },
                ],
                0,
            ),
        ],
    };
    let mut world = engine_with(def, 1);
    let out = render(&mut world, 256, 1);
    assert!(
        out.iter().all(|s| (s - 0.3).abs() < 1e-4),
        "MulAdd(x, 0, 0.3) should be a constant 0.3"
    );
}

/// Samples 0, 1, 32 and 63 of blocks 0-4 of `Lag.ar(in, lag)`, then block 0-4 of `Lag.kr(in, lag)`,
/// from compiled scsynth: `in` steps from 0 to 1 before block 1 and `lag` from 0.01 to 0.002 before
/// block 3, which the audio-rate `Lag` ramps its coefficient to across the block.
#[rustfmt::skip]
const LAG: [u32; 25] = [
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3c6a18a2, 0x3ce86c80, 0x3ec190cc, 0x3f1a15a6,
    0x3f1b8a6e, 0x3f1cf9e3, 0x3f409d50, 0x3f576d3f, 0x3f580a9a, 0x3f58ae63, 0x3f709efa, 0x3f7d77e2,
    0x3f7da4e2, 0x3f7dcec1, 0x3f7fc3b0, 0x3f7ff985,
    0x00000000, 0x3f1a15a6, 0x3f576d3f, 0x3f7f9822, 0x3f7ffef6,
];

#[test]
fn lag_matches_scsynth_across_a_step_and_a_lag_change() {
    let (input, lag) = (InputRef::Param(0), InputRef::Param(1));
    let u = |unit| InputRef::Unit { unit, output: 0 };
    let units = vec![
        unit("Lag", vec![input, lag], 1),
        UnitSpec::new("Lag", Rate::Control, vec![input, lag], 1),
        unit("DC", vec![u(1)], 1),
        unit("Out", vec![InputRef::Constant(0.0), u(0), u(2)], 0),
    ];
    let params = vec![Param::control("in", 0.0), Param::control("lag", 0.01)];
    let (mut controller, _nrt, mut world) = engine(Options::default());
    controller.add_synthdef(SynthDef {
        name: "test".to_string(),
        params,
        units,
    });
    let node = controller
        .synth_new("test", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    let (mut ar, mut krs) = (vec![], vec![]);
    for b in 0..5 {
        match b {
            1 => controller.set_control(node, 0, 1.0).unwrap(),
            3 => controller.set_control(node, 1, 0.002).unwrap(),
            _ => {}
        }
        let block = render(&mut world, 64, 2);
        ar.extend([0, 1, 32, 63].map(|i| block[2 * i].to_bits()));
        krs.push(block[1].to_bits());
    }
    assert_eq!([ar, krs].concat(), LAG);
}

#[test]
fn amplitude_follows_the_envelope() {
    // Amplitude(SinOsc.ar(440) * 0.5): tracks the ~0.5 peak magnitude.
    let def = SynthDef {
        name: "test".to_string(),
        params: vec![],
        units: vec![
            unit(
                "SinOsc",
                vec![InputRef::Constant(440.0), InputRef::Constant(0.0)],
                1,
            ),
            UnitSpec {
                name: "BinaryOpUGen".to_string(),
                rate: Rate::Audio,
                inputs: vec![
                    InputRef::Unit { unit: 0, output: 0 },
                    InputRef::Constant(0.5),
                ],
                num_outputs: 1,
                special_index: 2, // multiply
            },
            unit(
                "Amplitude",
                vec![
                    InputRef::Unit { unit: 1, output: 0 },
                    InputRef::Constant(0.01),
                    InputRef::Constant(0.05),
                ],
                1,
            ),
            unit(
                "Out",
                vec![
                    InputRef::Constant(0.0),
                    InputRef::Unit { unit: 2, output: 0 },
                ],
                0,
            ),
        ],
    };
    let mut world = engine_with(def, 1);
    let _ = render(&mut world, (SR * 0.2) as usize, 1); // settle the follower
    let out = render(&mut world, (SR * 0.1) as usize, 1);
    let mean = out.iter().sum::<f32>() / out.len() as f32;
    assert!(
        out.iter().all(|&s| s >= 0.0),
        "an amplitude envelope is non-negative"
    );
    assert!(
        (0.35..=0.55).contains(&mean),
        "expected the follower to track ~0.5, got {mean}"
    );
}

/// `Amplitude.ar`/`.kr(DC.ar(x), 0.01, 0.1)` with `x` 0, then 1, then -0.25: samples 0, 1 and 63 of
/// each block at audio rate, then each block at control rate, which steps over every audio sample
/// with control-rate coefficients (compiled scsynth's bits).
#[rustfmt::skip]
const AMPLITUDE: [u32; 12] = [
    0x00000000, 0x00000000, 0x00000000, 0x3b9cd000, 0x3c1c7000, 0x3e8759ba, 0x3e8758d3, 0x3e8757ec,
    0x3e8720d6, 0x00000000, 0x3f7fffff, 0x3eb5d3a6,
];

#[test]
fn amplitude_matches_scsynth_on_a_step() {
    let (u, c) = (
        |unit| InputRef::Unit { unit, output: 0 },
        InputRef::Constant,
    );
    let amp = |rate| UnitSpec::new("Amplitude", rate, vec![u(0), c(0.01), c(0.1)], 1);
    let dc = |input| unit("DC", vec![input], 1);
    let out = unit("Out", vec![c(0.0), u(1), u(3)], 0);
    let units = vec![
        dc(InputRef::Param(0)),
        amp(Rate::Audio),
        amp(Rate::Control),
        dc(u(2)),
        out,
    ];
    let (mut controller, _nrt, mut world) = engine(Options::default());
    let params = vec![Param::control("x", 0.0)];
    controller.add_synthdef(SynthDef {
        name: "test".to_string(),
        params,
        units,
    });
    let node = controller
        .synth_new("test", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    let (mut ar, mut kr) = (vec![], vec![]);
    for x in [0.0, 1.0, -0.25] {
        controller.set_control(node, 0, x).unwrap();
        let block = render(&mut world, 64, 2);
        ar.extend([0, 1, 63].map(|i| block[2 * i].to_bits()));
        kr.push(block[1].to_bits());
    }
    assert_eq!([ar, kr].concat(), AMPLITUDE);
}
