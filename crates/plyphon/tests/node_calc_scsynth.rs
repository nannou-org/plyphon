//! Values from SC_Node/Group/Graph.cpp and their units at ad64eee, compiled with a fake World.

use plyphon::{AddAction::Tail, Event, InputRef, Options, ROOT_GROUP_ID, Rate, SynthDef, UnitSpec};

fn c(value: f32) -> InputRef {
    InputRef::Constant(value)
}

fn u(unit: u32) -> InputRef {
    InputRef::Unit { unit, output: 0 }
}

fn kr(name: &str, inputs: Vec<InputRef>) -> UnitSpec {
    UnitSpec::new(name, Rate::Control, inputs, 1)
}

/// `units` with the last one's output on bus 0.
fn def(name: &str, mut units: Vec<UnitSpec>) -> SynthDef {
    let last = units.len() as u32;
    units.push(UnitSpec::new("DC", Rate::Audio, vec![u(last - 1)], 1));
    units.push(UnitSpec::new("Out", Rate::Audio, vec![c(0.), u(last)], 0));
    let (name, params) = (name.into(), vec![]);
    SynthDef {
        name,
        params,
        units,
    }
}

/// `Duty.kr` whose one-item duration list ends at once, requesting done action `code`.
fn duty(code: f32) -> Vec<UnitSpec> {
    let dseq = |v| UnitSpec::new("Dseq", Rate::Demand, vec![c(1.), c(v)], 1);
    vec![
        dseq(0.),
        dseq(1.),
        kr("Duty", vec![u(0), c(0.), c(code), u(1)]),
    ]
}

#[test]
fn a_neighbouring_group_freed_by_a_done_action_leaves_the_running_count_at_once() {
    let (mut ctl, _nrt, mut world) = plyphon::engine(Options::default());
    ctl.add_synthdef(def("two", vec![kr("DC", vec![c(2.)])]));
    let mut units = duty(6.);
    units.push(kr("NumRunningSynths", vec![u(2)]));
    ctl.add_synthdef(def("meter", units));
    let group = ctl.new_group(ROOT_GROUP_ID, Tail).unwrap();
    ctl.synth_new("meter", group, Tail).unwrap();
    let next = ctl.new_group(group, Tail).unwrap();
    ctl.synth_new("two", next, Tail).unwrap();
    ctl.synth_new("two", next, Tail).unwrap();
    let mut block = [0.; 64];
    world.fill(&mut block, 1);
    assert_eq!(block, [1.; 64]);
}

#[test]
fn a_traced_group_keeps_running_after_a_child_frees_it() {
    let (mut ctl, mut nrt, mut world) = plyphon::engine(Options::default());
    ctl.add_synthdef(def("two", vec![kr("DC", vec![c(2.)])]));
    ctl.add_synthdef(def("killer", duty(14.)));
    let group = ctl.new_group(ROOT_GROUP_ID, Tail).unwrap();
    ctl.synth_new("two", group, Tail).unwrap();
    ctl.synth_new("killer", group, Tail).unwrap();
    ctl.trace_node(group).unwrap();
    let mut block = [0.; 64];
    for _ in 0..3 {
        world.fill(&mut block, 1);
        assert_eq!(block, [3.; 64]);
    }
    assert!(!std::iter::from_fn(|| nrt.poll()).any(|e| matches!(e, Event::NodeEnded(_))));
}

#[test]
fn every_node_op_applies_past_max_nodes() {
    let options = Options {
        max_nodes: 4,
        ..Options::default()
    };
    let (mut ctl, mut nrt, mut world) = plyphon::engine(options);
    let mut units = vec![kr("PauseSelf", vec![c(1.)]); 4];
    units.extend([kr("FreeSelf", vec![c(1.)]), kr("DC", vec![c(1.)])]);
    ctl.add_synthdef(def("many", units));
    let synth = ctl.synth_new("many", ROOT_GROUP_ID, Tail).unwrap();
    let (mut block, mut events) = ([0.; 64], vec![]);
    for expected in [1., 0.] {
        world.fill(&mut block, 1);
        assert_eq!(block, [expected; 64]);
        events.extend(std::iter::from_fn(|| nrt.poll()).filter_map(|e| match e {
            Event::NodePaused(n) => Some((n.node, false)),
            Event::NodeEnded(n) => Some((n.node, true)),
            _ => None,
        }));
    }
    let off = (synth, false);
    assert_eq!(events, [off, off, off, (synth, true)]);
}
