//! `IEnvGen` against scsynth's own code. Each digest folds the bits of every sample that scsynth's
//! `IEnvGen` (LFUGens.cpp, compiled from source with floating-point contraction disabled) writes at
//! 48 kHz with 64-sample blocks, driven as the server drives it: the constructor, then whole blocks,
//! with the index as a param set at a block start or as an audio-rate staircase from the hardware
//! input. The envelope has one segment of every shape.

use plyphon::{
    AddAction, InputRef, Options, Param, ROOT_GROUP_ID, Rate, SynthDef, UnitSpec, engine,
};

const BLOCK: usize = 64;

/// Step, linear, exponential, sine, welch up and down, curve -2.5 and 0.7 (read as ints), squared,
/// cubed and hold: `(duration, shape, curve, endLevel)` per segment.
#[rustfmt::skip]
const SHAPES: [f32; 44] = [
    0.1, 0.0, 0.0, 0.5, 0.1, 1.0, 0.0, 0.2, 0.1, 2.0, 0.0, 0.9, 0.1, 3.0, 0.0, 0.3,
    0.1, 4.0, 0.0, 0.8, 0.1, 4.0, 0.0, 0.4, 0.1, 5.0, -2.5, 1.0, 0.1, 5.0, 0.7, 0.6,
    0.1, 6.0, 0.0, 0.1, 0.1, 7.0, 0.0, 0.7, 0.1, 8.0, 0.0, 0.2,
];

/// The index: a param with a value per block (the last repeats), or the audio staircase.
enum Index {
    Param(Vec<f32>),
    Audio,
}

/// Run `IEnvGen(index, offset, start, num_segments, total_dur, segments)` at `rate` for `blocks`
/// blocks and fold every sample it writes into a digest.
fn digest(rate: Rate, index: Index, head: [f32; 4], segments: &[f32], blocks: usize) -> u64 {
    let (params, index_ref, values) = match index {
        Index::Param(v) => (vec![Param::control("index", v[0])], InputRef::Param(0), v),
        Index::Audio => (vec![], InputRef::Unit { unit: 0, output: 0 }, vec![]),
    };
    let inputs = head.iter().chain(segments).map(|&v| InputRef::Constant(v));
    let mut units = vec![
        UnitSpec::new("In", Rate::Audio, vec![InputRef::Constant(1.0)], 1),
        UnitSpec::new(
            "IEnvGen",
            rate,
            std::iter::once(index_ref).chain(inputs).collect(),
            1,
        ),
        UnitSpec::new(
            "DC",
            Rate::Audio,
            vec![InputRef::Unit { unit: 1, output: 0 }],
            1,
        ),
    ];
    if rate == Rate::Audio {
        units.pop();
    }
    let last = InputRef::Unit {
        unit: units.len() as u32 - 1,
        output: 0,
    };
    units.push(UnitSpec::new(
        "Out",
        Rate::Audio,
        vec![InputRef::Constant(0.0), last],
        0,
    ));
    let (mut controller, _nrt, mut world) = engine(Options {
        sample_rate: 48_000.0,
        output_channels: 1,
        input_channels: 1,
        block_size: BLOCK,
        ..Options::default()
    });
    controller.add_synthdef(SynthDef {
        name: "i".to_string(),
        params,
        units,
    });
    let node = controller
        .synth_new("i", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    let mut buf = [0.0f32; BLOCK];
    let mut hash = 0xcbf29ce484222325u64;
    for b in 0..blocks {
        if let Some(&v) = values.get(b).or(values.last()) {
            controller.set_control(node, 0, v).unwrap();
        }
        let input: Vec<f32> = (0..BLOCK)
            .map(|j| ((b * BLOCK + j) / 3 % 400) as f32 * 0.003 - 0.1)
            .collect();
        world.fill_duplex(&mut buf, 1, &input, 1);
        let written = if rate == Rate::Control { 1 } else { BLOCK };
        for s in &buf[..written] {
            hash = (hash ^ s.to_bits() as u64).wrapping_mul(0x100000001b3);
        }
    }
    hash
}

#[test]
fn ienvgen_matches_scsynth() {
    let ramp: Vec<f32> = (0..24).map(|b| -0.15 + b as f32 * 0.055).collect();
    let holds = vec![0.95, 0.95, 1.0, 1.0, 1.02, 0.97];
    let env = |offset| [offset, 0.1, 11.0, 1.09];
    let (ar, kr) = (Rate::Audio, Rate::Control);
    let digests = [
        digest(ar, Index::Audio, env(0.0), &SHAPES, 20),
        digest(ar, Index::Audio, env(0.05), &SHAPES, 20),
        digest(ar, Index::Param(ramp.clone()), env(0.0), &SHAPES, 24),
        digest(ar, Index::Param(holds.clone()), env(0.02), &SHAPES, 6),
        digest(kr, Index::Param(ramp), env(0.0), &SHAPES, 24),
        digest(kr, Index::Param(holds), env(0.0), &SHAPES, 6),
        // `numSegments` 1e9 overflows the allocation size, so the unit is silenced.
        digest(
            ar,
            Index::Param(vec![0.5]),
            [0.0, 0.0, 1e9, 1.0],
            &[1.0, 1.0, 0.0, 1.0],
            2,
        ),
    ];
    assert_eq!(
        digests,
        [
            0x1369bc2b592201ca,
            0x1065e954b595580b,
            0xf4d58873c57be5a5,
            0x2d44a3d1275bab25,
            0xee743e2385abad0b,
            0x4ae2509296b1c866,
            0x8421ae126c7ced25,
        ]
    );
}
