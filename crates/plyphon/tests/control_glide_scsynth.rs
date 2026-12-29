//! Control inputs that glide across the block, against scsynth. Each digest folds the bits of every
//! sample that scsynth 3.14.1 writes to one channel in a non-real-time render at 48 kHz with
//! 64-sample blocks, with both params set at each block start.

use plyphon::{
    AddAction, InputRef, Options, Param, ROOT_GROUP_ID, Rate, SynthDef, UnitSpec, engine,
};

const BLOCK: usize = 64;
const PARAMS: [[f32; 10]; 2] = [
    [0.5, 0.7, 0.7, 0.0, 0.0, -0.3, 1.0, 0.001, 0.9, 0.9],
    [0.25, 0.25, -0.6, 1.0, 1.0, 0.3, 0.3, -1.0, 0.77, 0.77],
];
/// Two `LFSaw`s, and the params.
const S: InputRef = InputRef::Unit { unit: 0, output: 0 };
const T: InputRef = InputRef::Unit { unit: 1, output: 0 };
const A: InputRef = InputRef::Param(0);
const B: InputRef = InputRef::Param(1);

/// Each unit's name, rate, special index and inputs, and the digest of each of its outputs times `S`
/// (which brings `Pan2.kr` to audio rate).
type Case = (&'static str, Rate, i16, &'static [InputRef], &'static [u64]);
const AR: Rate = Rate::Audio;
const CASES: [Case; 12] = [
    ("BinaryOpUGen", AR, 2, &[S, A], &[0x7a55d93f952a19c4]),
    ("BinaryOpUGen", AR, 1, &[A, S], &[0x9817bbd03dc50c74]),
    ("BinaryOpUGen", AR, 30, &[S, A], &[0xd0309d7f50df3c47]),
    ("BinaryOpUGen", AR, 4, &[S, A], &[0xe207ad6432353d58]),
    ("BinaryOpUGen", AR, 5, &[S, A], &[0xd0efebaefbec33a2]),
    ("MulAdd", AR, 0, &[S, A, B], &[0xa22b6ac2b9a709a5]),
    ("MulAdd", AR, 0, &[S, T, B], &[0x5de46798876622fc]),
    ("Sum3", AR, 0, &[S, B, A], &[0x6e43e2c39aa5161e]),
    ("Sum4", AR, 0, &[T, S, B, A], &[0x807e1000a2853910]),
    ("Pan2", AR, 0, &[S, A, B], PAN_AK),
    ("Pan2", AR, 0, &[S, T, B], PAN_AA),
    ("Pan2", Rate::Control, 0, &[S, A, B], PAN_KR),
];
const PAN_AK: &[u64] = &[0x03ffa1301d8c9b15, 0x79ba801e36c1125f];
const PAN_AA: &[u64] = &[0xd0c89f0b2fc8a2a7, 0x381a0282ebfd152f];
const PAN_KR: &[u64] = &[0x0e5c417dbe8a06c9, 0x5f3f57163fac447b];

#[test]
fn control_inputs_glide_as_in_scsynth() {
    for (name, rate, special_index, inputs, digests) in CASES {
        let saw = |freq, phase| {
            let inputs = vec![InputRef::Constant(freq), InputRef::Constant(phase)];
            UnitSpec::new("LFSaw", AR, inputs, 1)
        };
        let channels = digests.len();
        let mut units = vec![saw(317.3, 0.1), saw(211.7, 0.3)];
        units.push(UnitSpec::new(name, rate, inputs.to_vec(), channels));
        units[2].special_index = special_index;
        let mut out = vec![InputRef::Constant(0.0)];
        for output in 0..channels as u32 {
            let inputs = vec![S, InputRef::Unit { unit: 2, output }];
            units.push(UnitSpec::new("BinaryOpUGen", AR, inputs, 1));
            units[3 + output as usize].special_index = 2;
            out.push(InputRef::Unit {
                unit: 3 + output,
                output: 0,
            });
        }
        units.push(UnitSpec::new("Out", AR, out, 0));
        let (mut controller, _nrt, mut world) = engine(Options {
            sample_rate: 48_000.0,
            output_channels: channels,
            block_size: BLOCK,
            ..Options::default()
        });
        controller.add_synthdef(SynthDef {
            name: "glide".to_string(),
            params: PARAMS.map(|p| Param::control("p", p[0])).to_vec(),
            units,
        });
        let node = controller
            .synth_new("glide", ROOT_GROUP_ID, AddAction::Tail)
            .unwrap();
        let mut buf = vec![0.0f32; BLOCK * channels];
        let mut hashes = vec![0xcbf29ce484222325u64; channels];
        for b in 0..PARAMS[0].len() {
            for (p, values) in PARAMS.iter().enumerate() {
                controller.set_control(node, p, values[b]).unwrap();
            }
            world.fill_duplex(&mut buf, channels, &[], 0);
            for frame in buf.chunks(channels) {
                for (hash, s) in hashes.iter_mut().zip(frame) {
                    *hash = (*hash ^ s.to_bits() as u64).wrapping_mul(0x100000001b3);
                }
            }
        }
        assert_eq!(
            hashes, digests,
            "{name} {rate:?} {special_index} {inputs:?}"
        );
    }
}

/// A scalar unit's output is not a control input: scsynth has no special case for `a % 0` with a
/// scalar `0`. `FreeSelfWhenDone` passes a scalar unit's output through.
#[test]
fn scalar_unit_outputs_stay_scalar() {
    let c = InputRef::Constant;
    let u = |unit| InputRef::Unit { unit, output: 0 };
    let mut units = vec![
        UnitSpec::new("DC", AR, vec![c(1.0)], 1),
        UnitSpec::new("Rand", Rate::Scalar, vec![c(0.0), c(0.0)], 1),
        UnitSpec::new("BinaryOpUGen", AR, vec![u(0), u(1)], 1),
        UnitSpec::new("Rand", Rate::Scalar, vec![c(0.6), c(0.6)], 1),
        UnitSpec::new("FreeSelfWhenDone", Rate::Control, vec![u(3)], 1),
        UnitSpec::new("DC", AR, vec![u(4)], 1),
        UnitSpec::new("Out", AR, vec![c(0.0), u(2), u(5)], 0),
    ];
    units[2].special_index = 5;
    let (mut controller, _nrt, mut world) = engine(Options {
        output_channels: 2,
        ..Options::default()
    });
    controller.add_synthdef(SynthDef {
        name: "scalar".to_string(),
        params: vec![],
        units,
    });
    controller
        .synth_new("scalar", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    let mut buf = [0.0f32; 2 * BLOCK];
    world.fill_duplex(&mut buf, 2, &[], 0);
    assert_eq!(buf.as_chunks::<2>().0, [[0.0, 0.6]; BLOCK]);
}
