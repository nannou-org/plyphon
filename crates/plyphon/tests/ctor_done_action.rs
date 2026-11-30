//! Done actions a constructor requests, as scsynth applies them. `Graph_FirstCalc` sets the synth's
//! calc function after every constructor has run (SC_Graph.cpp:668-684), which undoes a
//! constructor's `NodeEnd` or pause of its own synth; `Unit_DoneAction`'s effect on every other
//! node stands (SC_Node.cpp:377-480), and `Node_SetRun` has already sent the pause's `/n_off`
//! (SC_Node.cpp:262-283).

use bytemuck::{Pod, Zeroable};
use plyphon::{
    AddAction, BuildContext, BuildError, BuiltUnit, DoneAction, Event, InputRef, Options,
    ProcessCtx, ROOT_GROUP_ID, Rate, SynthDef, Unit, UnitDef, UnitSpec, engine, unit_spec,
};

const NAMES: [&str; 3] = ["a", "b", "c"];

/// A unit whose constructor alone requests done action `in0`, as `EnvGen` does when its gate is 0
/// at creation.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CtorDone(u32);

impl Unit for CtorDone {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        DoneAction::from_code(ctx.ins.control(0))
    }

    fn process(&mut self, _ctx: &mut ProcessCtx<'_>) -> DoneAction {
        DoneAction::Nothing
    }
}

impl UnitDef for CtorDone {
    fn build(&self, _ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(CtorDone(0)))
    }
}

/// `unit.kr(input)`, then `level` written to bus 0.
fn def(name: &str, unit: &str, input: f32, level: f32) -> SynthDef {
    let k = InputRef::Constant;
    let dc = InputRef::Unit { unit: 1, output: 0 };
    let units = vec![
        UnitSpec::new(unit, Rate::Control, vec![k(input)], 1),
        UnitSpec::new("DC", Rate::Audio, vec![k(level)], 1),
        UnitSpec::new("Out", Rate::Audio, vec![k(0.0), dc], 0),
    ];
    SynthDef {
        name: name.to_string(),
        params: vec![],
        units,
    }
}

/// Synths `a`, `b` and `c` in a group, `b` running `unit.kr(input)`; returns the synths running in
/// the third block, and the synths `/n_off` was sent for.
fn run(unit: &str, input: f32) -> (String, String) {
    let (mut controller, mut nrt, mut world) = engine(Options::default());
    controller
        .registry_mut()
        .register("CtorDone", Box::new(CtorDone(0)));
    controller.add_synthdef(def("a", "DC", 0.0, 1.0));
    controller.add_synthdef(def("b", unit, input, 2.0));
    controller.add_synthdef(def("c", "DC", 0.0, 4.0));
    let g = controller
        .new_group(ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    let ids = NAMES.map(|name| controller.synth_new(name, g, AddAction::Tail).unwrap());
    let mut buf = [0.0f32; 64 * 3];
    world.fill(&mut buf, 1);
    let bits = buf[buf.len() - 1] as usize;
    let running = (0..3)
        .filter(|i| bits >> i & 1 != 0)
        .map(|i| NAMES[i])
        .collect();
    nrt.process();
    let paused = std::iter::from_fn(|| nrt.poll())
        .filter_map(|event| match event {
            Event::NodePaused(n) => ids.iter().position(|&i| i == n.node).map(|i| NAMES[i]),
            _ => None,
        })
        .collect();
    (running, paused)
}

#[test]
fn a_constructor_done_action_spares_its_own_synth() {
    #[rustfmt::skip]
    let cases = [
        (1, "abc", "b"), (2, "abc", ""), (3, "bc", ""), (4, "ab", ""), (5, "bc", ""),
        (6, "ab", ""), (7, "bc", ""), (8, "ab", ""), (9, "bc", "a"), (10, "ab", "c"),
        (11, "bc", ""), (12, "ab", ""), (13, "b", ""), (14, "", ""),
    ];
    for (code, running, paused) in cases {
        let got = run("CtorDone", code as f32);
        assert_eq!(got, (running.into(), paused.into()), "done action {code}");
    }
}

#[test]
fn pause_self_on_a_high_trigger_sends_n_off_twice() {
    // `PauseSelf_Ctor` pauses, then resets `m_prevtrig`, so the first calc pauses again
    // (TriggerUGens.cpp:2343-2357).
    assert_eq!(run("PauseSelf", 1.0), ("ac".into(), "bb".into()));
}
