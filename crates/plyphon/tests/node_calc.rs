//! Done actions and pauses as scsynth's node calc functions apply them: each action a synth's units
//! request applies in unit order (`Unit_DoneAction`), `Node_End` deletes a node when the walk next
//! reaches it, a synth paused before its first block is constructed then (`Graph_NullFirstCalc`),
//! a paused group runs none of its nodes, and `PauseSelfWhenDone`/`FreeSelfWhenDone` clear once
//! they fire. The expected values come from
//! SC_Node.cpp, SC_Group.cpp, SC_Graph.cpp and TriggerUGens.cpp compiled unmodified with fake units.

use bytemuck::{Pod, Zeroable};
use plyphon::{
    AddAction, BuildContext, BuildError, BuiltUnit, DoneAction, Event, InputRef, Nrt, Options,
    ProcessCtx, ROOT_GROUP_ID, Rate, SynthDef, Unit, UnitDef, UnitSpec, World, engine, unit_spec,
};

const NAMES: [&str; 4] = ["a", "b", "c", "g"];

/// A test unit: `Act` requests done action `in0` on its second calc; `Src` outputs `SRC[block]`
/// and is done from block 2.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Test(u32, u32);

const SRC: [f32; 6] = [0.5, 0.25, 0.125, 1.0, 2.0, 3.0];

impl Unit for Test {
    fn init(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        *ctx.outs.control(0) = SRC[0];
        DoneAction::Nothing
    }

    fn process(&mut self, ctx: &mut ProcessCtx<'_>) -> DoneAction {
        let calc = self.1 as usize;
        self.1 += 1;
        if self.0 == 1 {
            *ctx.outs.control(0) = SRC[calc];
            if calc >= 2 {
                ctx.done.mark_done();
            }
        }
        match calc {
            1 if self.0 == 0 => DoneAction::from_code(ctx.ins.control(0)),
            _ => DoneAction::Nothing,
        }
    }
}

impl UnitDef for Test {
    fn build(&self, _ctx: &BuildContext<'_>) -> Result<BuiltUnit, BuildError> {
        Ok(unit_spec(*self))
    }
}

/// Each `unit.kr(input)` in turn, an input of `None` reading the unit before, then `DC.ar(level)`,
/// or `DC.ar` of the last unit if `level` is `None`, into `Out.ar(0)`.
fn def(name: &str, units: &[(&str, Option<f32>)], level: Option<f32>) -> SynthDef {
    let k = InputRef::Constant;
    let wire = |unit: usize| InputRef::Unit {
        unit: unit as u32,
        output: 0,
    };
    let mut specs: Vec<UnitSpec> = Vec::new();
    for (i, &(unit, input)) in units.iter().enumerate() {
        let input = input.map_or(wire(i.saturating_sub(1)), k);
        specs.push(UnitSpec::new(unit, Rate::Control, vec![input], 1));
    }
    let n = specs.len();
    let dc = level.map_or(wire(n.saturating_sub(1)), k);
    specs.push(UnitSpec::new("DC", Rate::Audio, vec![dc], 1));
    specs.push(UnitSpec::new("Out", Rate::Audio, vec![k(0.0), wire(n)], 0));
    SynthDef {
        name: name.to_string(),
        params: vec![],
        units: specs,
    }
}

fn setup() -> (plyphon::Controller, Nrt, World) {
    let (mut controller, nrt, world) = engine(Options::default());
    let registry = controller.registry_mut();
    registry.register("Act", Box::new(Test(0, 0)));
    registry.register("Src", Box::new(Test(1, 0)));
    (controller, nrt, world)
}

/// The first output sample of each of `n` blocks, and the notifications it sent for the nodes
/// `ids` (named `a`, `b`, `c`, `g`).
fn blocks(world: &mut World, nrt: &mut Nrt, ids: &[i32], n: usize) -> Vec<(f32, String)> {
    let mut buf = [0.0f32; 64];
    (0..n)
        .map(|_| {
            world.fill(&mut buf, 1);
            nrt.process();
            let sent: Vec<_> = std::iter::from_fn(|| nrt.poll())
                .filter_map(|event| {
                    let (state, n) = match event {
                        Event::NodeEnded(n) => ("end", n),
                        Event::NodePaused(n) => ("off", n),
                        Event::NodeResumed(n) => ("on", n),
                        _ => return None,
                    };
                    let name = NAMES[ids.iter().position(|&id| id == n.node)?];
                    Some(format!("{state} {name}"))
                })
                .collect();
            (buf[0], sent.join(", "))
        })
        .collect()
}

#[test]
fn every_done_action_applies_in_unit_order() {
    // Synths a, b, c (levels 1, 2, 4) in group g; b's units request `x` then `y` on its second
    // block; c is paused after the first block if `pause`.
    #[rustfmt::skip]
    let cases = [
        (2.0, 1.0, false, [7.0, 7.0, 5.0, 5.0], ["", "off b", "", ""]),
        (1.0, 2.0, false, [7.0, 7.0, 5.0, 5.0], ["", "off b", "end b", ""]),
        (9.0, 1.0, false, [7.0, 7.0, 4.0, 4.0], ["", "off a, off b", "", ""]),
        (4.0, 0.0, false, [7.0, 3.0, 1.0, 1.0], ["", "end c", "end b", ""]),
        (15.0, 0.0, true, [7.0, 7.0, 5.0, 5.0], ["", "off c, on c", "end b", ""]),
        (13.0, 0.0, false, [7.0, 3.0, 0.0, 0.0], ["", "end c", "end a, end b", ""]),
        (14.0, 0.0, false, [7.0, 7.0, 0.0, 0.0], ["", "", "end a, end b, end c, end g", ""]),
        (16.0, -1.0, false, [7.0; 4], [""; 4]),
    ];
    for (x, y, pause, outs, sent) in cases {
        let (mut controller, mut nrt, mut world) = setup();
        controller.add_synthdef(def("a", &[], Some(1.0)));
        controller.add_synthdef(def("b", &[("Act", Some(x)), ("Act", Some(y))], Some(2.0)));
        controller.add_synthdef(def("c", &[], Some(4.0)));
        let g = controller
            .new_group(ROOT_GROUP_ID, AddAction::Tail)
            .unwrap();
        let mut ids = ["a", "b", "c"]
            .map(|name| controller.synth_new(name, g, AddAction::Tail).unwrap())
            .to_vec();
        ids.push(g);
        let mut got = blocks(&mut world, &mut nrt, &ids, 1);
        if pause {
            controller.node_run(ids[2], false).unwrap();
        }
        got.extend(blocks(&mut world, &mut nrt, &ids, 3));
        let want: Vec<_> = outs.into_iter().zip(sent.map(String::from)).collect();
        assert_eq!(got, want, "done actions {x} then {y}");
    }
}

#[test]
fn a_synth_paused_before_its_first_block_is_constructed_then() {
    // `PauseSelf.kr(1)` pauses from its constructor, and again from its first calc.
    let (mut controller, mut nrt, mut world) = setup();
    controller.add_synthdef(def("b", &[("PauseSelf", Some(1.0))], Some(2.0)));
    controller.add_synthdef(def("t", &[], Some(2.0)));
    let b = controller
        .synth_new("b", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    controller.node_run(b, false).unwrap();
    let mut got = blocks(&mut world, &mut nrt, &[0, b], 1);
    controller.node_run(b, true).unwrap();
    got.extend(blocks(&mut world, &mut nrt, &[0, b], 2));
    assert_eq!(
        got,
        [
            (0.0, "off b, off b".into()),
            (2.0, "on b, off b".into()),
            (0.0, "".into())
        ]
    );

    // Resuming before the first block leaves it paused: `Node_SetRun` resumes only `Node_NullCalc`.
    let t = controller
        .synth_new("t", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    controller.node_run(t, false).unwrap();
    controller.node_run(t, true).unwrap();
    let got = blocks(&mut world, &mut nrt, &[0, t], 2);
    assert_eq!(got, [(0.0, "off b".into()), (0.0, "".into())]);
}

#[test]
fn a_when_done_unit_clears_once_it_fires() {
    // `PauseSelfWhenDone.kr(src)` passes `src` through until it pauses on `src` finishing, then
    // outputs 0 and never pauses again; with a constant input it outputs 0 from the start.
    let (mut controller, mut nrt, mut world) = setup();
    controller.add_synthdef(def(
        "b",
        &[("Src", Some(0.0)), ("PauseSelfWhenDone", None)],
        None,
    ));
    controller.add_synthdef(def("c", &[("FreeSelfWhenDone", Some(0.5))], None));
    let b = controller
        .synth_new("b", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    let mut got = blocks(&mut world, &mut nrt, &[0, b], 3);
    controller.node_run(b, true).unwrap();
    got.extend(blocks(&mut world, &mut nrt, &[0, b], 2));
    let want = [
        (0.5, ""),
        (0.25, ""),
        (0.125, "off b"),
        (0.0, "on b"),
        (0.0, ""),
    ];
    assert_eq!(got, want.map(|(o, s)| (o, s.to_string())));
    controller.free(b).unwrap();
    controller
        .synth_new("c", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    assert_eq!(
        blocks(&mut world, &mut nrt, &[], 2),
        vec![(0.0, String::new()); 2]
    );
}

#[test]
fn a_paused_group_runs_none_of_its_nodes() {
    let (mut controller, mut nrt, mut world) = setup();
    controller.add_synthdef(def("b", &[], Some(2.0)));
    let g = controller
        .new_group(ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    let ids = [
        0,
        controller.synth_new("b", g, AddAction::Tail).unwrap(),
        0,
        g,
    ];
    let mut got = blocks(&mut world, &mut nrt, &ids, 1);
    for run in [false, true] {
        controller.node_run(g, run).unwrap();
        got.extend(blocks(&mut world, &mut nrt, &ids, 1));
    }
    assert_eq!(
        got,
        [
            (2.0, "".into()),
            (0.0, "off g".into()),
            (2.0, "on g".into())
        ]
    );
}
