//! The control family: `TrigControl` (a `/n_set` is seen for one block then resets to 0),
//! `LagControl` and controls read through `/n_mapa`. The value is observed by routing the param
//! through `DC.ar` to the output.

use plyphon::{
    AddAction, InputRef, Options, Param, ROOT_GROUP_ID, Rate, SynthDef, UnitSpec, World, engine,
};

const BLOCK: usize = 64;

fn opts() -> Options {
    Options {
        sample_rate: 48_000.0,
        output_channels: 1,
        block_size: BLOCK,
        ..Options::default()
    }
}

fn one(world: &mut World) -> f32 {
    let mut buf = vec![0.0f32; BLOCK];
    world.fill(&mut buf, 1);
    buf[0]
}

/// `DC.ar(param) -> Out.ar(0)`: the parameter's value, observable as the output.
fn def(name: &str, param: Param) -> SynthDef {
    SynthDef {
        name: name.to_string(),
        params: vec![param],
        units: vec![
            UnitSpec::new("DC", Rate::Audio, vec![InputRef::Param(0)], 1),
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

#[test]
fn trig_control_pulses_one_block() {
    let (mut controller, _nrt, mut world) = engine(opts());
    controller.add_synthdef(def("t", Param::trig("t", 0.0)));
    let node = controller
        .synth_new("t", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();

    assert_eq!(one(&mut world), 0.0, "default 0: no pulse");
    controller.set_control(node, 0, 1.0).unwrap();
    assert_eq!(
        one(&mut world),
        1.0,
        "the /n_set is seen for exactly the block it lands in"
    );
    assert_eq!(one(&mut world), 0.0, "and resets to 0 the next block");
    assert_eq!(one(&mut world), 0.0, "stays 0 until set again");
}

#[test]
fn trig_control_default_fires_on_first_block() {
    let (mut controller, _nrt, mut world) = engine(opts());
    controller.add_synthdef(def("t2", Param::trig("t", 1.0)));
    controller
        .synth_new("t2", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();

    assert_eq!(
        one(&mut world),
        1.0,
        "a non-zero default fires on the first block"
    );
    assert_eq!(one(&mut world), 0.0, "then resets to 0");
}

/// The constructors read each control's constructor output: `TrigControl_Ctor`'s 0, and
/// `LagControl_Ctor`'s one step, which zaps 2e15 to 0. So `Ramp.ar(c)` starts at 0 though `c` is 1
/// or 2e15 in its first block (by hand from scsynth's IOUGens.cpp and FilterUGens.cpp).
#[test]
fn constructors_read_a_control_constructor_output() {
    for param in [Param::trig("t", 1.0), Param::lag("l", 2e15, 1.0)] {
        let (mut controller, _nrt, mut world) = engine(opts());
        let mut ramp = def("ramp", param);
        let inputs = vec![InputRef::Param(0), InputRef::Constant(1.0)];
        ramp.units[0] = UnitSpec::new("Ramp", Rate::Audio, inputs, 1);
        controller.add_synthdef(ramp);
        controller
            .synth_new("ramp", ROOT_GROUP_ID, AddAction::Tail)
            .unwrap();
        assert_eq!(one(&mut world), 0.0);
    }
}

#[test]
fn lag_control_dezippers_a_step() {
    let (mut controller, _nrt, mut world) = engine(opts());
    let lag = 0.01; // seconds
    controller.add_synthdef(def("lag", Param::lag("f", 1.0, lag)));
    let node = controller
        .synth_new("lag", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();

    assert_eq!(one(&mut world), 1.0, "holds at the seeded default");
    controller.set_control(node, 0, 0.0).unwrap();
    // First block after the step: a partial one-pole move to `b1`, which scsynth computes in double
    // precision (compiled scsynth's bits).
    let first = one(&mut world);
    assert_eq!(first.to_bits(), 0x3ecbd4b4, "de-zippers, not instant");
    // After ~lag seconds (lag * controlRate blocks) it settles to within 0.1% - the -60 dB target.
    // This also confirms the coefficient uses the *control* rate: at audio rate it would barely move
    // over the same span.
    let control_rate = 48_000.0 / BLOCK as f32; // = 750 blocks/s
    let blocks = (lag * control_rate).ceil() as usize; // ~8
    let mut last = first;
    for _ in 0..blocks {
        last = one(&mut world);
    }
    assert!(
        last < 0.01,
        "settles toward the target after the lag time: got {last}"
    );
}

/// A lagged control set between creation and the first block starts at the set value. The one-pole
/// state seeds from the live value slot at first calc (scsynth's `LagControl_Ctor` reads the
/// control *after* `/s_new`'s pairs or a same-block `/n_set` landed), so a create+set pair holds
/// the target from sample 0 rather than ramping from the default.
#[test]
fn lag_control_set_before_first_block_starts_at_set_value() {
    let (mut controller, _nrt, mut world) = engine(opts());
    controller.add_synthdef(def("lag-init", Param::lag("f", 0.0, 1.0)));
    let node = controller
        .synth_new("lag-init", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    controller.set_control(node, 0, 0.875).unwrap();

    assert_eq!(
        one(&mut world),
        0.875,
        "the first block holds the value set before it, not a ramp from the default"
    );
    assert_eq!(one(&mut world), 0.875, "and holds steady after");
}

#[test]
fn lag_control_zero_lag_is_instant() {
    let (mut controller, _nrt, mut world) = engine(opts());
    controller.add_synthdef(def("lag0", Param::lag("f", 0.0, 0.0)));
    let node = controller
        .synth_new("lag0", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();

    assert_eq!(one(&mut world), 0.0, "holds at the default");
    controller.set_control(node, 0, 1.0).unwrap();
    assert_eq!(
        one(&mut world),
        1.0,
        "a zero lag follows the step instantly"
    );
}

/// A lagged control stepped back to 0 settles to exactly 0. scsynth's `LagControl_next_k` and
/// `LagControl_next_1` (`IOUGens.cpp`) store `zapgremlins` of each step, so the one-pole stops at 0
/// once it falls under 1e-15 instead of resting on a denormal. A gate read through it must reach 0
/// before an `EnvGen` can trigger again.
#[test]
fn lag_control_settles_to_exact_zero() {
    let (mut controller, _nrt, mut world) = engine(opts());
    controller.add_synthdef(def("lag-zero", Param::lag("f", 0.0, 1.0 / 30.0)));
    let node = controller
        .synth_new("lag-zero", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    controller.set_control(node, 0, 1.0).unwrap();
    for _ in 0..100 {
        one(&mut world);
    }
    controller.set_control(node, 0, 0.0).unwrap();
    // 1e-15 is 300 dB down: five -60 dB lag times, about 125 blocks at 750 blocks/s.
    let mut last = 1.0;
    for _ in 0..150 {
        last = one(&mut world);
    }
    assert_eq!(last, 0.0, "settles to exactly 0 soon after five lag times");
    assert_eq!(one(&mut world), 0.0, "and stays there");
}

/// A reblocked `LagControl` steps once per World block, on its first tick (compiled scsynth's bits).
#[test]
fn reblocked_lag_control_steps_once_per_world_block() {
    let (mut controller, _nrt, mut world) = engine(opts());
    controller.add_synthdef_reblocked(def("lag16", Param::lag("f", 0.0, 0.01)), 16);
    let node = controller
        .synth_new("lag16", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    one(&mut world);
    controller.set_control(node, 0, 1.0).unwrap();
    let mut buf = [0.0f32; BLOCK];
    world.fill(&mut buf, 1);
    assert!(buf.iter().all(|s| s.to_bits() == 0x3f1a15a6), "{buf:?}");
}

/// `LagControl_Ctor` takes a step of its own, which zaps a start of 1e15 or more to 0, so the first
/// block steps up from 0 (compiled scsynth's bits).
#[test]
fn lag_control_constructor_zaps_a_huge_start() {
    let (mut controller, _nrt, mut world) = engine(opts());
    controller.add_synthdef(def("huge", Param::lag("f", 2e15, 1.0)));
    controller
        .synth_new("huge", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    let firsts = [one(&mut world), one(&mut world)].map(f32::to_bits);
    assert_eq!(firsts, [0x55856980, 0x5604cd00]);
}

/// `/n_mapa` on a control-rate param reads the first sample of the audio bus each block: here the
/// input, frame `k` of which is `k / 8`, mapped before block 2. Compiled scsynth's values: `Control`
/// passes it on, `LagControl` (0.01 s) lags it, and a scalar- or demand-rate `Control`, which
/// scsynth leaves out of the calc list (SC_GraphDef.cpp:339-353), keeps what its constructor read.
#[test]
fn n_mapa_reads_an_audio_bus_first_sample() {
    let plain = [0.5f32, 0.5, 16.0, 24.0, 32.0, 40.0].map(f32::to_bits);
    let lagged = [
        0x3f000000, 0x3f000000, 0x411d44f9, 0x4192de54, 0x41d48dd0, 0x420a9ccc,
    ];
    let ctor_only = |rate| Param {
        rate,
        ..Param::control("c", 0.5)
    };
    let params = [Param::control("c", 0.5), Param::lag("c", 0.5, 0.01)];
    let params = params
        .into_iter()
        .chain([Rate::Scalar, Rate::Demand].map(ctor_only));
    let held = [0x3f000000; 6];
    for (param, expected) in params.zip([plain, lagged, held, held]) {
        let (mut controller, _nrt, mut world) = engine(Options {
            input_channels: 1,
            ..opts()
        });
        controller.add_synthdef(def("mapa", param));
        let node = controller
            .synth_new("mapa", ROOT_GROUP_ID, AddAction::Tail)
            .unwrap();
        let mut out = [0.0f32; BLOCK];
        let mut firsts = vec![];
        for b in 0..6 {
            if b == 2 {
                controller.map_control_audio(node, 0, Some(1)).unwrap();
            }
            let input: Vec<f32> = (0..BLOCK).map(|k| (b * BLOCK + k) as f32 / 8.0).collect();
            world.fill_duplex(&mut out, 1, &input, 1);
            firsts.push(out[0].to_bits());
        }
        assert_eq!(firsts, expected);
    }
}

/// scsynth constructs and calcs a control UGen where the SynthDef lists it (`Graph_FirstCalc`,
/// `Graph_Calc`, SC_Graph.cpp:668-675, 706-756), so a control mapped to control bus 3 and listed
/// after a `ReplaceOut.kr(3, 7)` reads 7 in the first block (by hand from the C++).
#[test]
fn a_control_runs_at_its_place_in_the_synthdef() {
    let (mut controller, _nrt, mut world) = engine(opts());
    let mut def = def(
        "late",
        Param {
            position: 1,
            ..Param::control("c", 0.0)
        },
    );
    let write = vec![InputRef::Constant(3.0), InputRef::Constant(7.0)];
    def.units
        .insert(0, UnitSpec::new("ReplaceOut", Rate::Control, write, 0));
    def.units[2].inputs[1] = InputRef::Unit { unit: 1, output: 0 };
    controller.add_synthdef(def);
    let node = controller
        .synth_new("late", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    controller.map_control(node, 0, Some(3)).unwrap();
    assert_eq!(one(&mut world), 7.0);
}
