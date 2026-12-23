//! `Saw` and `Pulse` against scsynth. Each digest folds the bits of every sample that scsynth 3.14.1
//! writes in a non-real-time render at 48 kHz with 64-sample blocks, with each param set at a block
//! start. The freq steps cross harmonic counts both ways, so each case runs the crossfade and the
//! plain calc. A zero freq and a width of 8.5 overflow scsynth's `int32` casts.

use plyphon::{
    AddAction, InputRef, Options, Param, ROOT_GROUP_ID, Rate, SynthDef, UnitSpec, engine,
};

const BLOCK: usize = 64;
const BLOCKS: usize = 10;
const FREQS: [f32; 9] = [
    220.0, 221.0, 330.7, 5000.0, 5000.0, 40.0, 0.0, -440.0, 100.0,
];
const WIDTHS: [f32; 9] = [0.5, 0.3, 0.3, 0.9, 0.1, 0.1, 8.5, 0.0, 1.0];
const SAW: u64 = 0xe5e61fca2ffbb486;
const PULSE: u64 = 0x5f0eeba04c53c3e9;

/// Run `name` with one param per input, set to `values[p][block]` (the last repeats), and fold every
/// sample it writes into a digest.
fn digest(name: &str, values: &[&[f32]]) -> u64 {
    let params = (0..values.len())
        .map(|p| Param::control(format!("p{p}"), values[p][0]))
        .collect();
    let inputs = (0..values.len() as u32).map(InputRef::Param).collect();
    let osc = InputRef::Unit { unit: 0, output: 0 };
    let units = vec![
        UnitSpec::new(name, Rate::Audio, inputs, 1),
        UnitSpec::new("Out", Rate::Audio, vec![InputRef::Constant(0.0), osc], 0),
    ];
    let (mut controller, _nrt, mut world) = engine(Options {
        sample_rate: 48_000.0,
        output_channels: 1,
        block_size: BLOCK,
        ..Options::default()
    });
    controller.add_synthdef(SynthDef {
        name: "bl".to_string(),
        params,
        units,
    });
    let node = controller
        .synth_new("bl", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    let mut buf = [0.0f32; BLOCK];
    let mut hash = 0xcbf29ce484222325u64;
    for b in 0..BLOCKS {
        for (p, v) in values.iter().enumerate() {
            controller
                .set_control(node, p, v[b.min(v.len() - 1)])
                .unwrap();
        }
        world.fill_duplex(&mut buf, 1, &[], 0);
        for s in &buf {
            hash = (hash ^ s.to_bits() as u64).wrapping_mul(0x100000001b3);
        }
    }
    hash
}

#[test]
fn saw_matches_scsynth() {
    assert_eq!(digest("Saw", &[&FREQS]), SAW);
}

#[test]
fn pulse_matches_scsynth() {
    assert_eq!(digest("Pulse", &[&FREQS, &WIDTHS]), PULSE);
}
