//! The LF oscillators against scsynth's own code. Each digest folds the bits of every sample that
//! scsynth's unit (LFUGens.cpp, compiled from source with floating-point contraction disabled)
//! writes at 48 kHz with 64-sample blocks, driven as the server drives it: the constructor, then
//! whole blocks, with each param set at a block start and each audio input from the hardware input.
//! Together the scenarios run every calc function of `LFPulse`, `LFSaw`, `LFPar`, `LFCub`, `LFTri`,
//! `VarSaw`, `SyncSaw`, `Impulse` and `LFGauss`.

use plyphon::{
    AddAction, InputRef, Options, Param, ROOT_GROUP_ID, Rate, SynthDef, UnitSpec, engine,
};

const BLOCK: usize = 64;
const AUDIO_INPUTS: usize = 5;

/// A constant, a param with a value per block (the last repeats), or audio input `n`.
enum In {
    C(f32),
    P(&'static [f32]),
    A(u32),
}
use In::{A, C, P};

/// Audio input `which` at sample `n`.
fn seq(which: usize, n: usize) -> f32 {
    match which {
        0 => 200.0 + (n % 37) as f32 * 31.25,
        1 => (n % 41) as f32 * 25.0 - 500.0,
        2 => (n / 16 % 8) as f32 * 0.125,
        3 => 0.002 + (n % 23) as f32 * 0.0005,
        _ => 0.05 + (n % 29) as f32 * 0.01,
    }
}

/// Run `name` at `rate` for `blocks` blocks and fold every sample it writes into a digest.
fn digest(name: &str, rate: Rate, ins: &[In], blocks: usize) -> u64 {
    let mut units: Vec<UnitSpec> = (1..=AUDIO_INPUTS)
        .map(|bus| UnitSpec::new("In", Rate::Audio, vec![InputRef::Constant(bus as f32)], 1))
        .collect();
    let mut params = vec![];
    let mut values = vec![];
    let inputs = ins
        .iter()
        .map(|i| match *i {
            C(v) => InputRef::Constant(v),
            P(v) => {
                params.push(Param::control(format!("p{}", params.len()), v[0]));
                values.push(v);
                InputRef::Param(params.len() as u32 - 1)
            }
            A(n) => InputRef::Unit { unit: n, output: 0 },
        })
        .collect();
    units.push(UnitSpec::new(name, rate, inputs, 1));
    if rate == Rate::Control {
        let osc = InputRef::Unit {
            unit: units.len() as u32 - 1,
            output: 0,
        };
        units.push(UnitSpec::new("DC", Rate::Audio, vec![osc], 1));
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
        input_channels: AUDIO_INPUTS,
        block_size: BLOCK,
        ..Options::default()
    });
    controller.add_synthdef(SynthDef {
        name: "lf".to_string(),
        params,
        units,
    });
    let node = controller
        .synth_new("lf", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    let mut buf = [0.0f32; BLOCK];
    let mut hash = 0xcbf29ce484222325u64;
    for b in 0..blocks {
        for (p, v) in values.iter().enumerate() {
            controller
                .set_control(node, p, v[b.min(v.len() - 1)])
                .unwrap();
        }
        let input: Vec<f32> = (0..BLOCK * AUDIO_INPUTS)
            .map(|i| seq(i % AUDIO_INPUTS, b * BLOCK + i / AUDIO_INPUTS))
            .collect();
        world.fill_duplex(&mut buf, 1, &input, AUDIO_INPUTS);
        let written = if rate == Rate::Control { 1 } else { BLOCK };
        for s in &buf[..written] {
            hash = (hash ^ s.to_bits() as u64).wrapping_mul(0x100000001b3);
        }
    }
    hash
}

#[test]
fn lf_oscillators_match_scsynth() {
    use Rate::{Audio as Ar, Control as Kr};
    #[rustfmt::skip]
    let cases: [(&str, Rate, &[In], usize, u64); 33] = [
        ("LFPulse", Ar, &[C(1000.0), C(0.0), C(0.5)], 4, 0x7684e2bf546bb725),
        ("LFPulse", Ar, &[A(0), C(0.6), P(&[0.5, 0.5, 0.8, 0.2])], 8, 0x5ccf9ef094054b25),
        ("LFPulse", Ar, &[P(&[700.0, 700.0, 1500.0, -300.0]), C(1.5), C(0.7)], 6, 0x9aeea89405ee8125),
        ("LFPulse", Kr, &[P(&[40.0, 40.0, 90.0]), C(0.25), P(&[0.5, 0.3])], 60, 0x6f9a769cbf34ac55),
        ("LFSaw", Ar, &[P(&[220.0, 220.0, -330.0, -330.0, 1000.0]), C(1.5)], 8, 0x4e2bb2231d038aad),
        ("LFSaw", Ar, &[A(1), C(-0.25)], 8, 0x7a525587ef705193),
        ("LFSaw", Kr, &[P(&[3.0, 3.0, -5.0]), C(0.0)], 60, 0x3d45e97fea49762a),
        ("LFPar", Ar, &[P(&[300.0, 300.0, 900.0]), C(0.5)], 6, 0xc449843170ca0e70),
        ("LFPar", Ar, &[A(0), C(3.5)], 6, 0x05243fa8c70582fd),
        ("LFCub", Ar, &[P(&[300.0, 300.0, 900.0]), C(0.25)], 6, 0x9b873e81b0dbdbdb),
        ("LFCub", Ar, &[A(0), C(1.7)], 6, 0x61ba4710f51f1a61),
        ("LFTri", Ar, &[P(&[300.0, 300.0, 900.0]), C(5.0)], 6, 0xeb1b8f2f9ef39475),
        ("LFTri", Ar, &[A(0), C(-1.0)], 6, 0xf7aaebb597dfb21b),
        ("VarSaw", Ar, &[P(&[300.0, 300.0, 700.0]), C(1.25), P(&[0.5, 0.1, 0.95, 1.2])], 8, 0x0ebb6a62c5abedf6),
        ("VarSaw", Ar, &[A(0), C(0.0), C(0.3)], 6, 0x34241b4f78e0ebda),
        ("SyncSaw", Ar, &[P(&[110.0, 220.0]), P(&[440.0, 300.0])], 8, 0x1a5ac044d4a79c70),
        ("SyncSaw", Ar, &[A(0), C(600.0)], 6, 0x2ae64c2d265547e5),
        ("SyncSaw", Ar, &[C(150.0), A(0)], 6, 0x946d97f59f0cfa5f),
        ("SyncSaw", Ar, &[A(0), A(1)], 6, 0xf91f8c1bcfb67667),
        ("Impulse", Ar, &[C(375.0), C(0.0)], 4, 0xaa667be7a36bb725),
        ("Impulse", Ar, &[C(-500.0), C(0.0)], 4, 0x747f87f741ebb725),
        ("Impulse", Ar, &[C(300.0), P(&[0.0, 0.0, 0.5, 0.5, 0.9])], 8, 0x82759ce930054b25),
        ("Impulse", Ar, &[P(&[300.0, 300.0, 1200.0, -400.0, -400.0]), C(0.3)], 8, 0x999b139b61054b25),
        ("Impulse", Ar, &[P(&[300.0, 900.0, 900.0]), P(&[0.0, 0.25, 0.25, 0.75])], 8, 0xdd6e390afe054b25),
        ("Impulse", Ar, &[A(0), P(&[0.1, 0.1, 0.6])], 6, 0x3f799a080b6e8125),
        ("Impulse", Ar, &[A(1), A(2)], 8, 0x4e5a9cde01054b25),
        ("Impulse", Ar, &[A(0), C(0.5)], 6, 0x3b9509bb59ee8125),
        ("Impulse", Kr, &[P(&[20.0, 20.0, 37.0]), C(0.0)], 60, 0x5899a52bd8b4ac55),
        ("Impulse", Ar, &[C(0.0), C(f32::NAN)], 2, 0x8421ae126c7ced25),
        ("LFGauss", Ar, &[P(&[0.004, 0.004, 0.002]), C(0.2), C(0.1), P(&[1.0, 1.0, 1.0, 0.0]), C(0.0)], 10, 0xbdbf971e1a80e60c),
        ("LFGauss", Ar, &[A(3), C(0.15), C(-0.3), C(1.0), C(0.0)], 8, 0x17c4230077573880),
        ("LFGauss", Ar, &[A(3), A(4), C(0.0), C(1.0), C(0.0)], 8, 0x5ce7f5528b96c0e3),
        ("LFGauss", Kr, &[C(0.1), C(0.3), C(0.0), C(1.0), C(0.0)], 60, 0x7647552df6a91d40),
    ];
    let failed: Vec<String> = cases
        .iter()
        .enumerate()
        .filter(|(_, (name, rate, ins, blocks, expected))| {
            digest(name, *rate, ins, *blocks) != *expected
        })
        .map(|(i, (name, ..))| format!("{i}: {name}"))
        .collect();
    assert!(failed.is_empty(), "differ from scsynth: {failed:?}");
}
