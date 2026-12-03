//! `EnvGen` against scsynth's own code: each expected value is the bit pattern scsynth's `EnvGen`
//! (LFUGens.cpp, compiled from source with nova-simd and floating-point contraction disabled)
//! produces at 48 kHz with 64-sample blocks, driven as the server drives it: every constructor in
//! SynthDef order, then whole blocks, with a gate change applied at the start of a block.
//!
//! - An audio-rate gate, `LFPulse.ar(375, 0.3, 0.25)`, rises at sample 26 and falls at sample 58
//!   of blocks 1 and 3, so `EnvGen_next_aa` retriggers and releases on the sample the gate moves.
//!   The gate is 0 in the constructor, whose calc ends the envelope and requests its done action,
//!   which scsynth drops.
//! - An envelope with `loopNode` 1 and `releaseNode` 3 loops while gated, releases when the gate
//!   falls, then frees the synth: at audio rate (`EnvGen_next_ak_nova`) and control rate.
//! - Two x86-64 paths: a linear ramp filled four lanes at a time as nova-simd's SSE build sums
//!   them, and a stage too long for an `int` counter, which `cvttsd2si` makes `INT_MIN`.

use plyphon::{
    AddAction, InputRef, Options, Param, ROOT_GROUP_ID, Rate, SynthDef, UnitSpec, engine,
};

const BLOCK: usize = 64;

/// `initialLevel, numSegments, releaseNode, loopNode`, then `(level, time, shape, curve)` per
/// segment: an attack (sine) to 1, a decay (curve -3) to the 0.4 sustain at release node 2, and a
/// release (welch) longer than the gate's low time.
#[rustfmt::skip]
const GATED: [f32; 16] = [
    0.0, 3.0, 2.0, -99.0,
    1.0, 0.0005, 3.0, 0.0,
    0.4, 0.0001, 5.0, -3.0,
    0.0, 0.0025, 4.0, 0.0,
];

/// A linear attack, then a loop from node 1 over an exponential and a sine segment back to release
/// node 3, then a curve -4 release. Each time is a whole number of samples at 48 kHz.
#[rustfmt::skip]
const LOOPED: [f32; 20] = [
    0.0, 4.0, 3.0, 1.0,
    1.0, 100.0 / 48000.0, 1.0, 0.0,
    0.3, 150.0 / 48000.0, 2.0, 0.0,
    0.8, 60.0 / 48000.0, 3.0, 0.0,
    0.0, 100.0 / 48000.0, 5.0, -4.0,
];

/// `EnvGen(gate, 1, 0, time_scale, 2, env)` at `rate`.
fn env_gen(rate: Rate, gate: InputRef, time_scale: f32, env: &[f32]) -> UnitSpec {
    let head = [1.0, 0.0, time_scale, 2.0];
    let inputs = std::iter::once(gate)
        .chain(head.iter().chain(env).map(|&v| InputRef::Constant(v)))
        .collect();
    UnitSpec::new("EnvGen", rate, inputs, 1)
}

/// Run `units` (the last writing the signal) into `Out.ar(0)` for `blocks` blocks, closing the
/// `gate` parameter at block `release`, and return every sample's bits.
fn render(mut units: Vec<UnitSpec>, release: usize, blocks: usize) -> Vec<u32> {
    let last = units.len() as u32 - 1;
    units.push(UnitSpec::new(
        "Out",
        Rate::Audio,
        vec![
            InputRef::Constant(0.0),
            InputRef::Unit {
                unit: last,
                output: 0,
            },
        ],
        0,
    ));
    let (mut controller, _nrt, mut world) = engine(Options {
        sample_rate: 48_000.0,
        output_channels: 1,
        block_size: BLOCK,
        ..Options::default()
    });
    controller.add_synthdef(SynthDef {
        name: "e".to_string(),
        params: vec![Param::control("gate", 1.0)],
        units,
    });
    let node = controller
        .synth_new("e", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    let mut buf = vec![0.0f32; BLOCK];
    let mut out = vec![];
    for b in 0..blocks {
        if b == release {
            controller.set_control(node, 0, 0.0).unwrap();
        }
        world.fill(&mut buf, 1);
        out.extend(buf.iter().map(|s| s.to_bits()));
    }
    out
}

#[test]
fn an_audio_rate_gate_moves_the_envelope_on_its_own_sample() {
    let pulse = [375.0, 0.3, 0.25].map(InputRef::Constant).to_vec();
    let units = vec![
        UnitSpec::new("LFPulse", Rate::Audio, pulse, 1),
        env_gen(
            Rate::Audio,
            InputRef::Unit { unit: 0, output: 0 },
            1.0,
            &GATED,
        ),
    ];
    assert_eq!(render(units, usize::MAX, 4), AUDIO_GATE);
}

#[test]
fn a_gated_envelope_loops_to_its_loop_node_until_released() {
    let units = vec![env_gen(Rate::Audio, InputRef::Param(0), 1.0, &LOOPED)];
    let out = render(units, 9, 14);
    let picked: Vec<u32> = out
        .chunks(BLOCK)
        .flat_map(|b| [0, 1, 17, 31, 32, 47, 62, 63].map(|i| b[i]))
        .collect();
    assert_eq!(picked, LOOP_AR);

    let units = vec![
        env_gen(Rate::Control, InputRef::Param(0), 4.0, &LOOPED),
        UnitSpec::new(
            "DC",
            Rate::Audio,
            vec![InputRef::Unit { unit: 0, output: 0 }],
            1,
        ),
    ];
    let out = render(units, 30, 40);
    let per_block: Vec<u32> = out.chunks(BLOCK).map(|b| b[0]).collect();
    assert_eq!(per_block, LOOP_KR);
}

#[test]
fn ramps_and_overlong_stages_match_x86_scsynth() {
    // Lane 2 is `start + (slope + slope)`; NEON's `start + slope + slope` differs in the last bit.
    let ramp = [0.0, 1.0, -99.0, -99.0, 0.3, 0.1, 1.0, 0.0];
    let units = vec![env_gen(Rate::Audio, InputRef::Param(0), 1.0, &ramp)];
    let lanes = [0x3b83126f, 0x3b851eb9, 0x3b872b02, 0x3b89374c];
    assert_eq!(render(units, usize::MAX, 2)[BLOCK..BLOCK + 4], lanes);

    // At a time scale of 1e30 the stage is `INT_MIN` samples, so it lasts one sample.
    let units = vec![env_gen(Rate::Audio, InputRef::Param(0), 1e30, &ramp)];
    let first = [0x00000000, 0x06a6274c, 0x3e99999a, 0x3e99999a];
    assert_eq!(render(units, usize::MAX, 1)[..4], first);
}

const AUDIO_GATE: [u32; 256] = [
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x3b8c2ad9, 0x3c8b915b, 0x3d1be50b, 0x3d8930a2, 0x3dd39b2d,
    0x3e15f619, 0x3e48506b, 0x3e7fffff, 0x3e9e0875, 0x3ebdbe08, 0x3ede95d5, 0x3effffff, 0x3f10b514,
    0x3f2120fb, 0x3f30fbc5, 0x3f3fffff, 0x3f4debe4, 0x3f5a8279, 0x3f658c9a, 0x3f6ed9eb, 0x3f7641af,
    0x3f7ba375, 0x3f7ee7aa, 0x3f800000, 0x3f34e03f, 0x3f0caa3b, 0x3eee487a, 0x3ecccccd, 0x3ecccccd,
    0x3ecccccd, 0x3ecccccd, 0x3ecccccd, 0x3eccc84f, 0x3eccbad6, 0x3ecca461, 0x3ecc84f3, 0x3ecc5c8c,
    0x3ecc2b2e, 0x3ecbf0dc, 0x3ecbad97, 0x3ecb6163, 0x3ecb0c44, 0x3ecaae3c, 0x3eca4751, 0x3ec9d786,
    0x3ec95ee0, 0x3ec8dd65, 0x3ec8531b, 0x3ec7c007, 0x3ec72430, 0x3ec67f9d, 0x3ec5d255, 0x3ec51c60,
    0x3ec45dc5, 0x3ec3968d, 0x3ec2c6c1, 0x3ec1ee69, 0x3ec10d90, 0x3ec0243f, 0x3ebf3281, 0x3ebe385f,
    0x3ebd35e5, 0x3ebc2b1f, 0x3ebb1818, 0x3eb9fcdb, 0x3eb8d977, 0x3eb7adf6, 0x3eb67a67, 0x3eb53ed7,
    0x3eb3fb54, 0x3eb2afeb, 0x3eb15cac, 0x3eb001a6, 0x3eae9ee7, 0x3ead347f, 0x3eabc27e, 0x3eaa48f4,
    0x3ea8c7f3, 0x3ea73f89, 0x3ea5afca, 0x3ea418c7, 0x3ea27a90, 0x3ea0d539, 0x3e9f28d5, 0x3e9d7574,
    0x3e9bbb2c, 0x3e99fa0f, 0x3e983231, 0x3e9663a6, 0x3e948e82, 0x3e92b2da, 0x3e90d0c3, 0x3e8ee851,
    0x3e8cf99b, 0x3e8b04b5, 0x3e8909b7, 0x3e8708b6, 0x3e8501c8, 0x3e82f505, 0x3e80e283, 0x3e7d94b4,
    0x3e795943, 0x3e7512e1, 0x3e70c1c0, 0x3e6c660f, 0x3e67ffff, 0x3e638fc3, 0x3e5f158a, 0x3e5a9189,
    0x3e5603f2, 0x3e516cf7, 0x3e4ccccc, 0x3e4823a6, 0x3e4371b9, 0x3e3eb738, 0x3e39f45a, 0x3e352954,
    0x3e30565c, 0x3e2b7ba7, 0x3e26996d, 0x3e21afe4, 0x3e1cbf44, 0x3e17c7c3, 0x3e12c99a, 0x3e0dc500,
    0x3e08ba2f, 0x3e03a95e, 0x3dfd258e, 0x3e026983, 0x3e0ddce6, 0x3e20bac8, 0x3e3ab085, 0x3e5b4c67,
    0x3e80ffcd, 0x3e97104b, 0x3eaf770a, 0x3ec9c927, 0x3ee59357, 0x3f012df0, 0x3f0fd258, 0x3f1e76c0,
    0x3f2cdb05, 0x3f3ac01d, 0x3f47e92c, 0x3f541c8b, 0x3f5f24cb, 0x3f68d197, 0x3f70f890, 0x3f7775ff,
    0x3f7c2d78, 0x3f7f0a51, 0x3f800000, 0x3f34e03f, 0x3f0caa3b, 0x3eee487a, 0x3ecccccd, 0x3ecccccd,
    0x3ecccccd, 0x3ecccccd, 0x3ecccccd, 0x3eccc84f, 0x3eccbad6, 0x3ecca461, 0x3ecc84f3, 0x3ecc5c8c,
];

/// Samples 0, 1, 17, 31, 32, 47, 62 and 63 of each block.
const LOOP_AR: [u32; 112] = [
    0x00000000, 0x3c23d70a, 0x3e2e147a, 0x3e9eb851, 0x3ea3d70a, 0x3ef0a3d6, 0x3f1eb851, 0x3f2147ae,
    0x3f23d70a, 0x3f266666, 0x3f4f5c28, 0x3f733332, 0x3f75c28f, 0x3f6a5dd2, 0x3f4fc828, 0x3f4e1eec,
    0x3f4c7915, 0x3f4ad69e, 0x3f326475, 0x3f1f6e7c, 0x3f1e2832, 0x3f0c378d, 0x3ef89fb2, 0x3ef6a2e3,
    0x3ef4aa1f, 0x3ef2b567, 0x3ed5751f, 0x3ebec50c, 0x3ebd3ea0, 0x3ea7c73c, 0x3e9c65aa, 0x3e9df625,
    0x3e9fdd62, 0x3ea21a0a, 0x3eebba99, 0x3f23bc4c, 0x3f26d4c5, 0x3f488c95, 0x3f425cb4, 0x3f411869,
    0x3f3fd63c, 0x3f3e9628, 0x3f2ba798, 0x3f1ca376, 0x3f1b9e1e, 0x3f0d1430, 0x3effcc01, 0x3efe2130,
    0x3efc7928, 0x3efad3e8, 0x3ee1e96f, 0x3ece263b, 0x3eccce49, 0x3eb9abea, 0x3ea85331, 0x3ea73a58,
    0x3ea6234e, 0x3ea50e1b, 0x3e9df625, 0x3ed3e2de, 0x3ed9999a, 0x3f1d5d4a, 0x3f4439c2, 0x3f45d30d,
    0x3f474454, 0x3f488c95, 0x3f411869, 0x3f30341f, 0x3f2f0e20, 0x3f1eb34f, 0x3f0fdfa7, 0x3f0eef9a,
    0x3f0e011d, 0x3f085518, 0x3e8d44ef, 0x3e1cd82a, 0x3e164765, 0x3d9b62f1, 0x3d176df9, 0x3d0fd46c,
    0x3d088729, 0x3d018330, 0x3c41028a, 0x3b162ad3, 0x3aeb5e70, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
];

/// The first sample of each block.
const LOOP_KR: [u32; 40] = [
    0x00000000, 0x3e23d70a, 0x3ea3d70a, 0x3ef5c28f, 0x3f23d70a, 0x3f4ccccc, 0x3f75c28f, 0x3f59c8f9,
    0x3f40fe98, 0x3f2b06a1, 0x3f178ed6, 0x3f064e5a, 0x3eee0933, 0x3ed2f0b3, 0x3ebaedc8, 0x3ea5a692,
    0x3ec3c50b, 0x3f07a04a, 0x3f316910, 0x3f4a9a29, 0x3f376a53, 0x3f260ba7, 0x3f165216, 0x3f0815c0,
    0x3ef66515, 0x3edf0f8c, 0x3ec9efb9, 0x3eb6d007, 0x3ea57ff7, 0x3ec20ddd, 0x3f052d96, 0x3e8a1935,
    0x3e0cf035, 0x3d8b3c24, 0x3d000ac5, 0x3c42e3fd, 0x3adcbd53, 0x00000000, 0x00000000, 0x00000000,
];
