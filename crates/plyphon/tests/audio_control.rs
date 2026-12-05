//! AudioControl (rate-aware params): an audio-rate parameter's value is lifted to an audio wire each
//! block, so it feeds audio-rate inputs. Mapped with `/n_map` the wire ramps to the control bus, and
//! with `/n_mapa` it copies the audio bus, as scsynth's `AudioControl` does.

use plyphon::{
    AddAction, InputRef, Options, Param, ROOT_GROUP_ID, Rate, SynthDef, SynthDefHeader, UnitSpec,
    World, engine,
};

const BLOCK: usize = 64;

/// One output, so private audio buses start at 1.
fn opts() -> Options {
    Options {
        sample_rate: 48_000.0,
        output_channels: 1,
        input_channels: 0,
        block_size: BLOCK,
        ..Options::default()
    }
}

fn block(world: &mut World) -> Vec<f32> {
    let mut buf = vec![0.0f32; BLOCK];
    world.fill(&mut buf, 1);
    buf
}

fn one(world: &mut World) -> f32 {
    block(world)[0]
}

/// `Out.ar(0, amp)` where `amp` is an audio param. `Out.ar` reads an *audio* input, so this only
/// produces the param's value if the param resolved to an audio wire (a control param would read as
/// an empty audio slice -> silence).
fn audio_param_def() -> SynthDef {
    SynthDef {
        name: "ac".to_string(),
        params: vec![Param::audio("amp", 0.3)],
        units: vec![UnitSpec::new(
            "Out",
            Rate::Audio,
            vec![InputRef::Constant(0.0), InputRef::Param(0)],
            0,
        )],
    }
}

#[test]
fn audio_control_lifts_value_to_an_audio_wire() {
    let (mut controller, _nrt, mut world) = engine(opts());
    controller.add_synthdef(audio_param_def());
    let node = controller
        .synth_new("ac", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();

    assert!(
        (one(&mut world) - 0.3).abs() < 1e-6,
        "audio param reads its default through an audio wire"
    );
    controller.set_control(node, 0, 0.7).unwrap();
    assert!(
        (one(&mut world) - 0.7).abs() < 1e-6,
        "/n_set updates the audio param's value slot, and the audio wire follows"
    );
}

/// Samples 0, 1, 17 and 63 of blocks 2-4, from compiled scsynth: the param is set to 0.5 before
/// block 1, mapped to control bus 0 at 0.7 before block 2, and the bus moves to 0.2 before block 3.
/// The ramp starts at the constructor's 0.3, as an unmapped `AudioControl` keeps its ramp start, and
/// accumulates; reblocked, each sample is computed from the World block's slope.
#[rustfmt::skip]
const RAMPS: [[u32; 12]; 2] = [
    [0x3e99999a, 0x3e9ccccd, 0x3ecffffd, 0x3f3199a3, 0x3f33333d, 0x3f31333d, 0x3f11333d, 0x3e54ccee,
     0x3e4ccced, 0x3e4cccec, 0x3e4cccec, 0x3e4cccec],
    [0x3e99999a, 0x3e9ccccd, 0x3ed00000, 0x3f31999a, 0x3f333333, 0x3f313333, 0x3f113333, 0x3e54cccc,
     0x3e4ccccd, 0x3e4ccccd, 0x3e4ccccd, 0x3e4ccccd],
];

#[test]
fn audio_control_ramps_to_an_n_mapped_bus() {
    for (reblock, ramp) in [None, Some(16)].into_iter().zip(RAMPS) {
        let (mut controller, _nrt, mut world) = engine(opts());
        controller.add_synthdef_header(
            audio_param_def(),
            SynthDefHeader {
                reblock,
                ..Default::default()
            },
        );
        let node = controller
            .synth_new("ac", ROOT_GROUP_ID, AddAction::Tail)
            .unwrap();
        let mut picked = vec![];
        for b in 0..5 {
            match b {
                1 => controller.set_control(node, 0, 0.5).unwrap(),
                2 => {
                    controller.set_control_bus(0, 0.7).unwrap();
                    controller.map_control(node, 0, Some(0)).unwrap();
                }
                3 => controller.set_control_bus(0, 0.2).unwrap(),
                _ => {}
            }
            let block = block(&mut world);
            if b >= 2 {
                picked.extend([0, 1, 17, 63].map(|i| block[i].to_bits()));
            }
        }
        assert_eq!(picked, ramp);
    }
}

#[test]
fn n_mapa_reads_an_audio_bus_as_in_feedback_does() {
    // writer: DC.ar(v) -> Out.ar(1) writes private audio bus 1.
    let writer = SynthDef {
        name: "writer".to_string(),
        params: vec![Param::control("v", 0.0)],
        units: vec![
            UnitSpec::new("DC", Rate::Audio, vec![InputRef::Param(0)], 1),
            UnitSpec::new(
                "Out",
                Rate::Audio,
                vec![
                    InputRef::Constant(1.0),
                    InputRef::Unit { unit: 0, output: 0 },
                ],
                0,
            ),
        ],
    };
    // Output 1 of a two-output `AudioControl`, as compiled scsynth: a writer after it is read a block
    // late, one before it at once, marking the bus used so the next late read is silence unless a new
    // map of output 0 clears the mark. The last write is read the block after; unmapped reads 0.3.
    let mut ac = audio_param_def();
    ac.params.push(Param {
        channel: 1,
        ..Param::audio("b", 0.3)
    });
    ac.units[0].inputs[1] = InputRef::Param(1);
    for reblock in [None, Some(16)] {
        let (mut controller, _nrt, mut world) = engine(opts());
        controller.add_synthdef(writer.clone());
        controller.add_synthdef_header(
            ac.clone(),
            SynthDefHeader {
                reblock,
                ..Default::default()
            },
        );
        let ac = controller
            .synth_new("ac", ROOT_GROUP_ID, AddAction::Tail)
            .unwrap();
        let w = controller
            .synth_new("writer", ROOT_GROUP_ID, AddAction::Tail)
            .unwrap();
        controller.map_control_audio(ac, 1, Some(1)).unwrap();
        let mut firsts = vec![];
        for b in 0..9 {
            controller.set_control(w, 0, b as f32 + 1.0).unwrap();
            match b {
                2 | 4 => controller.move_node(w, ac, AddAction::Before).unwrap(),
                3 => controller.move_node(w, ac, AddAction::After).unwrap(),
                5 => {
                    controller.move_node(w, ac, AddAction::After).unwrap();
                    controller.map_control_audio(ac, 0, Some(3)).unwrap();
                }
                6 => controller.free(w).unwrap(),
                8 => controller.map_control_audio(ac, 1, None).unwrap(),
                _ => {}
            }
            firsts.push(one(&mut world));
        }
        assert_eq!(firsts, [0.0, 1.0, 3.0, 0.0, 5.0, 5.0, 6.0, 0.0, 0.3]);
    }
}
