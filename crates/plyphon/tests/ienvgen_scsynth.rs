//! Sample-bit digests from scsynth's `IEnvGen` (LFUGens.cpp, compiled with floating-point
//! contraction disabled), rendered at 48 kHz in 64-sample blocks.

use plyphon::{
    AddAction, InputRef, Options, Param, ROOT_GROUP_ID, Rate, SynthDef, UnitSpec, engine,
};

const BLOCK: usize = 64;

// Every shape, including both Welch directions and both integer curve branches.
// Each segment is (duration, shape, curve, end level).
#[rustfmt::skip]
const SHAPES: [f32; 44] = [
    0.1, 0.0, 0.0, 0.5, 0.1, 1.0, 0.0, 0.2, 0.1, 2.0, 0.0, 0.9, 0.1, 3.0, 0.0, 0.3,
    0.1, 4.0, 0.0, 0.8, 0.1, 4.0, 0.0, 0.4, 0.1, 5.0, -2.5, 1.0, 0.1, 5.0, 0.7, 0.6,
    0.1, 6.0, 0.0, 0.1, 0.1, 7.0, 0.0, 0.7, 0.1, 8.0, 0.0, 0.2,
];

fn wire(unit: u32) -> InputRef {
    InputRef::Unit { unit, output: 0 }
}

// Use one index per block, or a hardware-input staircase for 20 blocks.
fn digest(rate: Rate, indices: Option<&[f32]>, header: [f32; 4], segments: &[f32]) -> u64 {
    let (params, index) = match indices {
        Some(values) => (vec![Param::control("index", values[0])], InputRef::Param(0)),
        None => (vec![], wire(0)),
    };
    let mut inputs = vec![index];
    let envelope = header.into_iter().chain(segments.iter().copied());
    inputs.extend(envelope.map(InputRef::Constant));
    let mut units = vec![
        UnitSpec::new("In", Rate::Audio, vec![InputRef::Constant(1.0)], 1),
        UnitSpec::new("IEnvGen", rate, inputs, 1),
    ];
    let written = if rate == Rate::Control {
        units.push(UnitSpec::new("DC", Rate::Audio, vec![wire(1)], 1));
        1
    } else {
        BLOCK
    };
    let output = vec![InputRef::Constant(0.0), wire(units.len() as u32 - 1)];
    units.push(UnitSpec::new("Out", Rate::Audio, output, 0));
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
    let mut buf = [0.0; BLOCK];
    let mut hash = 0xcbf29ce484222325u64;
    for block in 0..indices.map_or(20, |values| values.len()) {
        if let Some(values) = indices {
            controller.set_control(node, 0, values[block]).unwrap();
        }
        let input: [f32; BLOCK] =
            std::array::from_fn(|sample| ((block * BLOCK + sample) / 3 % 400) as f32 * 0.003 - 0.1);
        world.fill_duplex(&mut buf, 1, &input, 1);
        for sample in &buf[..written] {
            hash = (hash ^ sample.to_bits() as u64).wrapping_mul(0x100000001b3);
        }
    }
    hash
}

#[test]
fn ienvgen_matches_scsynth() {
    let ramp: [f32; 24] = std::array::from_fn(|block| -0.15 + block as f32 * 0.055);
    let holds = [0.95, 0.95, 1.0, 1.0, 1.02, 0.97];
    let (ar, kr) = (Rate::Audio, Rate::Control);
    let shapes = |rate, indices, offset| digest(rate, indices, [offset, 0.1, 11.0, 1.09], &SHAPES);
    let staircase = shapes(ar, None, 0.05);
    assert_eq!(staircase, 0x1065e954b595580b, "offset staircase");
    assert_eq!(shapes(ar, Some(&ramp), 0.0), 0xf4d58873c57be5a5, "ar ramp");
    assert_eq!(shapes(kr, Some(&ramp), 0.0), 0xee743e2385abad0b, "kr ramp");
    let held = shapes(kr, Some(&holds), 0.0);
    assert_eq!(held, 0x4ae2509296b1c866, "kr holds");

    // A curve past `int`, a NaN curve and a NaN shape truncate to x86-64's `INT_MIN`.
    #[rustfmt::skip]
    let casts = [0.5, 5.0, 3e9, 1.0, 0.5, 5.0, f32::NAN, 0.0, 0.5, f32::NAN, 0.0, 1.0];
    let cast = digest(kr, Some(&[0.25, 0.75, 1.25]), [0.0, 0.0, 3.0, 1.5], &casts);
    assert_eq!(cast, 0x5a5d5de7fb8f2fb7, "int casts");

    // A billion segments overflows the allocation size and silences the unit.
    let oversized = digest(
        ar,
        Some(&[0.5; 2]),
        [0.0, 0.0, 1e9, 1.0],
        &[1.0, 1.0, 0.0, 1.0],
    );
    assert_eq!(oversized, 0x8421ae126c7ced25);
}
