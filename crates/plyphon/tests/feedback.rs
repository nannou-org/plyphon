//! Feedback buses: `LocalIn`/`LocalOut` form a one-block feedback loop. A comb `sum = injection +
//! coef*LocalIn`, fed back via `LocalOut`, decays by `coef` each block once the injection stops.

use plyphon::{
    AddAction, InputRef, Options, Param, ROOT_GROUP_ID, Rate, SynthDef, SynthDefHeader, UnitSpec,
    World, engine,
};

const SR: f64 = 48_000.0;
const BLOCK: usize = 64;
const COEF: f32 = 0.5;

fn opts() -> Options {
    Options {
        sample_rate: SR,
        output_channels: 1,
        block_size: BLOCK,
        ..Options::default()
    }
}

/// Render one control block; return its first sample.
fn one(world: &mut World) -> f32 {
    let mut buf = vec![0.0f32; BLOCK];
    world.fill(&mut buf, 1);
    buf[0]
}

#[test]
fn feedback_comb_decays_by_coef() {
    // Unit order matters: LocalIn is calc-ordered *before* LocalOut, so it reads last block's write
    // (the one-block delay). sum = DC(In.kr(bus 0)) + COEF*LocalIn; Out and LocalOut both take sum.
    let (mut controller, _nrt, mut world) = engine(opts());
    let def = SynthDef {
        name: "comb".to_string(),
        params: vec![],
        units: vec![
            // 0: LocalIn.ar(1) - last block's fed-back sum.
            UnitSpec::new("LocalIn", Rate::Audio, vec![InputRef::Constant(0.0)], 1),
            // 1: MulAdd.ar(LocalIn, COEF, 0) - scale the feedback.
            UnitSpec::new(
                "MulAdd",
                Rate::Audio,
                vec![
                    InputRef::Unit { unit: 0, output: 0 },
                    InputRef::Constant(COEF),
                    InputRef::Constant(0.0),
                ],
                1,
            ),
            // 2: In.kr(bus 0) - the host's injection level.
            UnitSpec::new("In", Rate::Control, vec![InputRef::Constant(0.0)], 1),
            // 3: DC.ar(injection) - lift it to audio rate.
            UnitSpec::new(
                "DC",
                Rate::Audio,
                vec![InputRef::Unit { unit: 2, output: 0 }],
                1,
            ),
            // 4: sum = injection + COEF*LocalIn  (BinaryOpUGen add, special_index 0).
            UnitSpec::new(
                "BinaryOpUGen",
                Rate::Audio,
                vec![
                    InputRef::Unit { unit: 3, output: 0 },
                    InputRef::Unit { unit: 1, output: 0 },
                ],
                1,
            ),
            // 5: Out.ar(0, sum).
            UnitSpec::new(
                "Out",
                Rate::Audio,
                vec![
                    InputRef::Constant(0.0),
                    InputRef::Unit { unit: 4, output: 0 },
                ],
                0,
            ),
            // 6: LocalOut.ar(sum) - feed the sum back for next block.
            UnitSpec::new(
                "LocalOut",
                Rate::Audio,
                vec![InputRef::Unit { unit: 4, output: 0 }],
                0,
            ),
        ],
    };
    controller.add_synthdef_header(def, locals(1, 0, None));
    controller.set_control_bus(0, 1.0).unwrap(); // inject 1.0
    controller
        .synth_new("comb", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();

    // Block 1: LocalIn reads silence -> sum = injection = 1.0.
    assert!(
        (one(&mut world) - 1.0).abs() < 1e-6,
        "first block is the injection"
    );
    controller.set_control_bus(0, 0.0).unwrap(); // stop injecting
    // Each subsequent block: sum = COEF * last block's sum.
    let mut expected = COEF;
    for _ in 0..6 {
        let got = one(&mut world);
        assert!(
            (got - expected).abs() < 1e-5,
            "feedback should decay by COEF: got {got}, expected {expected}"
        );
        expected *= COEF;
    }
}

/// A header with `audio` and `control` local bus channels and the given `reblock`.
fn locals(audio: usize, control: usize, reblock: Option<usize>) -> SynthDefHeader {
    SynthDefHeader {
        reblock,
        num_local_audio_bus_channels: audio,
        num_local_control_bus_channels: control,
        ..Default::default()
    }
}

/// A constant input.
fn c(v: f32) -> InputRef {
    InputRef::Constant(v)
}

/// Output `output` of unit `unit`.
fn u(unit: u32, output: u32) -> InputRef {
    InputRef::Unit { unit, output }
}

/// Start `units` with `header` after `idle` blocks; render three blocks of `outs` channels.
fn render_local(
    units: Vec<UnitSpec>,
    header: SynthDefHeader,
    idle: usize,
    outs: usize,
) -> Vec<f32> {
    let (mut controller, _nrt, mut world) = engine(Options {
        output_channels: outs,
        ..opts()
    });
    let name = "local".to_string();
    controller.add_synthdef_header(
        SynthDef {
            name,
            params: vec![],
            units,
        },
        header,
    );
    world.fill(&mut vec![0.0; BLOCK * idle], 1);
    controller
        .synth_new("local", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    let mut buf = vec![0.0; BLOCK * 3 * outs];
    world.fill(&mut buf, outs);
    buf
}

#[test]
fn local_in_reads_what_local_out_wrote_this_tick_or_the_last() {
    // As compiled scsynth (IOUGens.cpp:2226-2266): `LocalIn.ar(1, 0.5)` before `LocalOut.ar` of a
    // phasor counting from the synth's start reads the previous tick's write, the first sample of
    // each tick over three blocks. Its stamps start at -1, so a synth started in the server's first
    // block reads the silent bus in its first tick, and one started later its default.
    for bs in [64, 16] {
        for idle in [0, 2] {
            let units = vec![
                UnitSpec::new("LocalIn", Rate::Audio, vec![c(0.5)], 1),
                UnitSpec::new(
                    "Phasor",
                    Rate::Audio,
                    vec![c(0.0), c(1.0), c(0.0), c(1e9), c(0.0)],
                    1,
                ),
                UnitSpec::new("LocalOut", Rate::Audio, vec![u(1, 0)], 0),
                UnitSpec::new("Out", Rate::Audio, vec![c(0.0), u(0, 0)], 0),
            ];
            let reblock = (bs < BLOCK).then_some(bs);
            let out = render_local(units, locals(1, 0, reblock), idle, 1);
            let firsts: Vec<f32> = out.iter().step_by(bs).copied().collect();
            let expected = (0..3 * BLOCK / bs).map(|t| match t {
                0 if idle == 0 => 0.0,
                0 => 0.5,
                t => ((t - 1) * bs) as f32,
            });
            assert_eq!(
                firsts,
                expected.collect::<Vec<_>>(),
                "block {bs}, idle {idle}"
            );
        }
    }
}

#[test]
fn local_buses_sum_writers_and_skip_units_wider_than_them() {
    // As compiled scsynth: two `LocalOut.ar(1)` sum before `LocalIn.ar(2, [0.5, 0.25])` reads them
    // in the same tick, a 3-channel `LocalOut` writes nothing and a 3-channel `LocalIn` outputs
    // zeros on a 2-channel bus; likewise on a 1-channel control bus.
    let units = vec![
        UnitSpec::new("DC", Rate::Audio, vec![c(1.0)], 1),
        UnitSpec::new("LocalOut", Rate::Audio, vec![u(0, 0)], 0),
        UnitSpec::new("LocalOut", Rate::Audio, vec![u(0, 0)], 0),
        UnitSpec::new("LocalOut", Rate::Audio, vec![u(0, 0); 3], 0),
        UnitSpec::new("LocalIn", Rate::Audio, vec![c(0.5), c(0.25)], 2),
        UnitSpec::new("LocalIn", Rate::Audio, vec![c(0.5); 3], 3),
        UnitSpec::new("LocalOut", Rate::Control, vec![c(0.25)], 0),
        UnitSpec::new("LocalOut", Rate::Control, vec![c(0.125)], 0),
        UnitSpec::new("LocalIn", Rate::Control, vec![c(0.5)], 1),
        UnitSpec::new("LocalIn", Rate::Control, vec![c(0.5); 2], 2),
        UnitSpec::new("K2A", Rate::Audio, vec![u(8, 0)], 1),
        UnitSpec::new("K2A", Rate::Audio, vec![u(9, 0)], 1),
        UnitSpec::new(
            "Out",
            Rate::Audio,
            vec![c(0.0), u(4, 0), u(4, 1), u(5, 0), u(10, 0), u(11, 0)],
            0,
        ),
    ];
    // The second block, past `K2A`'s ramp from the constructor's value.
    let out = render_local(units, locals(2, 1, None), 1, 5);
    assert_eq!(out[5 * BLOCK..][..5], [2.0, 0.25, 0.0, 0.375, 0.0]);
}

#[test]
fn in_feedback_reads_a_bus() {
    // Write 0.5 to audio bus channel 1, then read it back with InFeedback in the same block.
    let (mut controller, _nrt, mut world) = engine(Options {
        output_channels: 2,
        ..opts()
    });
    controller.add_synthdef(SynthDef {
        name: "fb".to_string(),
        params: vec![],
        units: vec![
            UnitSpec::new("DC", Rate::Audio, vec![InputRef::Constant(0.5)], 1),
            // Out.ar(1, 0.5): write channel 1 (touched, so not silenced).
            UnitSpec::new(
                "Out",
                Rate::Audio,
                vec![
                    InputRef::Constant(1.0),
                    InputRef::Unit { unit: 0, output: 0 },
                ],
                0,
            ),
            // InFeedback.ar(1): read channel 1 - here same-block (Out is ordered first).
            UnitSpec::new("InFeedback", Rate::Audio, vec![InputRef::Constant(1.0)], 1),
            // Out.ar(0, inFeedback): route it to channel 0.
            UnitSpec::new(
                "Out",
                Rate::Audio,
                vec![
                    InputRef::Constant(0.0),
                    InputRef::Unit { unit: 2, output: 0 },
                ],
                0,
            ),
        ],
    });
    controller
        .synth_new("fb", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();

    let mut buf = vec![0.0f32; BLOCK * 2];
    world.fill(&mut buf, 2);
    assert!(
        (buf[0] - 0.5).abs() < 1e-6,
        "InFeedback should read channel 1's value (0.5), got {}",
        buf[0]
    );
}

/// `DC.ar(value) -> Out.ar(bus)`: a constant writer onto a private audio bus.
fn writer_def(name: &str, value: f32, bus: f32) -> SynthDef {
    SynthDef {
        name: name.to_string(),
        params: vec![],
        units: vec![
            UnitSpec::new("DC", Rate::Audio, vec![InputRef::Constant(value)], 1),
            UnitSpec::new(
                "Out",
                Rate::Audio,
                vec![
                    InputRef::Constant(bus),
                    InputRef::Unit { unit: 0, output: 0 },
                ],
                0,
            ),
        ],
    }
}

/// `<reader>.ar(bus) -> Out.ar(0)`: routes a private-bus read to the output.
fn reader_def(name: &str, reader: &str, bus: f32) -> SynthDef {
    SynthDef {
        name: name.to_string(),
        params: vec![],
        units: vec![
            UnitSpec::new(reader, Rate::Audio, vec![InputRef::Constant(bus)], 1),
            UnitSpec::new(
                "Out",
                Rate::Audio,
                vec![
                    InputRef::Constant(0.0),
                    InputRef::Unit { unit: 0, output: 0 },
                ],
                0,
            ),
        ],
    }
}

/// Engine with one output, no inputs: private audio channels start at bus 1.
fn private_bus_engine() -> (plyphon::Controller, plyphon::Nrt, World) {
    engine(Options {
        input_channels: 0,
        ..opts()
    })
}

#[test]
fn in_before_writer_reads_silence() {
    // The reader runs *before* the writer each block, so the bus holds last block's audio when it
    // reads - which `In.ar` must treat as stale (zero), not re-emit (scsynth's touched check).
    let (mut controller, _nrt, mut world) = private_bus_engine();
    controller.add_synthdef(reader_def("read", "In", 1.0));
    controller.add_synthdef(writer_def("write", 0.8, 1.0));
    controller
        .synth_new("read", ROOT_GROUP_ID, AddAction::Head)
        .unwrap();
    controller
        .synth_new("write", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    for block in 0..4 {
        let got = one(&mut world);
        assert!(
            got.abs() < 1e-6,
            "In.ar before its writer should read silence, got {got} (block {block})"
        );
    }
}

#[test]
fn in_feedback_reads_last_block_unless_it_read_it_then() {
    // As compiled scsynth's `InFeedback`, reblocked or not: a writer after the reader is read a block
    // late, one before it at once, which marks the bus used so the next late read is silence. A bus
    // last written two blocks ago reads as silence.
    for reblock in [None, Some(16)] {
        let (mut controller, _nrt, mut world) = private_bus_engine();
        controller
            .add_synthdef_header(reader_def("read", "InFeedback", 1.0), locals(0, 0, reblock));
        controller.add_synthdef(writer_def("write", 0.8, 1.0));
        let [r, w] = ["read", "write"].map(|def| {
            controller
                .synth_new(def, ROOT_GROUP_ID, AddAction::Tail)
                .unwrap()
        });
        let mut firsts = vec![];
        for b in 0..6 {
            match b {
                2 => controller.move_node(w, r, AddAction::Before).unwrap(),
                3 => controller.move_node(w, r, AddAction::After).unwrap(),
                4 => controller.free(w).unwrap(),
                _ => {}
            }
            firsts.push(one(&mut world));
        }
        assert_eq!(firsts, [0.0, 0.8, 0.8, 0.0, 0.8, 0.0]);
    }
}

#[test]
fn in_keeps_its_last_bus_for_a_bus_number_off_the_bus() {
    // As compiled scsynth: bus -1 leaves `In`/`InFeedback` reading bus 1, and bus 200 reads as
    // silence since the channel it names is past the last bus. NaN converts to x86's `INT_MIN`,
    // which keeps the window and passes the bus guard.
    for reader in ["In", "InFeedback"] {
        let (mut controller, _nrt, mut world) = private_bus_engine();
        let mut read = reader_def("read", reader, 0.0);
        read.params.push(Param::control("bus", 1.0));
        read.units[0].inputs[0] = InputRef::Param(0);
        controller.add_synthdef(read);
        controller.add_synthdef(writer_def("write", 0.5, 1.0));
        let [_, r] = ["write", "read"].map(|def| {
            controller
                .synth_new(def, ROOT_GROUP_ID, AddAction::Tail)
                .unwrap()
        });
        let firsts = [1.0, -1.0, 200.0, f32::NAN].map(|bus| {
            controller.set_control(r, 0, bus).unwrap();
            one(&mut world)
        });
        assert_eq!(firsts, [0.5, 0.5, 0.0, 0.5], "{reader}");
    }
}

#[test]
fn control_rate_in_feedback_reads_each_ticks_first_sample() {
    // As compiled scsynth: a reblocked `InFeedback.kr` reads each tick's first `Phasor` sample.
    let (mut c, _nrt, mut world) = private_bus_engine();
    let mut write = writer_def("write", 0.0, 1.0);
    let phasor = [0.0, 1.0, 0.0, 1e9, 0.0].map(InputRef::Constant).to_vec();
    write.units[0] = UnitSpec::new("Phasor", Rate::Audio, phasor, 1);
    let mut read = reader_def("read", "InFeedback", 1.0);
    read.units[0].rate = Rate::Control;
    let held = UnitSpec::new("DC", Rate::Audio, vec![read.units[1].inputs[1]], 1);
    read.units.insert(1, held);
    read.units[2].inputs[1] = InputRef::Unit { unit: 1, output: 0 };
    c.add_synthdef(write);
    c.add_synthdef_header(read, locals(0, 0, Some(16)));
    for def in ["write", "read"] {
        c.synth_new(def, ROOT_GROUP_ID, AddAction::Tail).unwrap();
    }
    let mut buf = [0.0f32; 2 * BLOCK];
    world.fill(&mut buf, 1);
    assert_eq!([0, 48, 64, 112].map(|j| buf[j]), [0.0, 48.0, 64.0, 112.0]);
}

#[test]
fn reblocked_in_judges_its_bus_on_the_first_tick() {
    // As compiled scsynth: a reblocked `In.ar` does not read a later `ReplaceOut` in its own graph.
    let (mut c, _nrt, mut world) = private_bus_engine();
    let (mut read, mut write) = (reader_def("read", "In", 1.0), writer_def("w", 0.5, 1.0));
    write.units[1].name = "ReplaceOut".to_string();
    write.units[1].inputs[1] = InputRef::Unit { unit: 2, output: 0 };
    read.units.extend(write.units);
    c.add_synthdef_reblocked(read, 16);
    c.synth_new("read", ROOT_GROUP_ID, AddAction::Tail).unwrap();
    let mut buf = [0.0f32; 128];
    world.fill(&mut buf, 1);
    assert!(buf.iter().all(|&s| s == 0.0), "{buf:?}");
}

#[test]
fn in_after_writer_reads_live() {
    // The writer runs first, so the bus is touched when the reader runs: `In.ar` reads it live.
    let (mut controller, _nrt, mut world) = private_bus_engine();
    controller.add_synthdef(reader_def("read", "In", 1.0));
    controller.add_synthdef(writer_def("write", 0.8, 1.0));
    controller
        .synth_new("write", ROOT_GROUP_ID, AddAction::Head)
        .unwrap();
    controller
        .synth_new("read", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    let got = one(&mut world);
    assert!(
        (got - 0.8).abs() < 1e-6,
        "In.ar after its writer should read the live 0.8, got {got}"
    );
}

#[test]
fn in_goes_silent_when_writer_freed() {
    // The "frozen buzz": once the writer is freed the bus keeps its final block, which `In.ar`
    // must stop re-emitting.
    let (mut controller, _nrt, mut world) = private_bus_engine();
    controller.add_synthdef(reader_def("read", "In", 1.0));
    controller.add_synthdef(writer_def("write", 0.8, 1.0));
    controller
        .synth_new("write", ROOT_GROUP_ID, AddAction::Head)
        .unwrap();
    controller
        .synth_new("read", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    let live = one(&mut world);
    assert!((live - 0.8).abs() < 1e-6, "live read, got {live}");
    // Free by def name lookup: re-add would complicate - just free every node via the group.
    controller.free_all(ROOT_GROUP_ID).unwrap();
    controller.add_synthdef(reader_def("read2", "In", 1.0));
    controller
        .synth_new("read2", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    let got = one(&mut world);
    assert!(
        got.abs() < 1e-6,
        "In.ar of a writer-less bus should read silence, got {got}"
    );
}
