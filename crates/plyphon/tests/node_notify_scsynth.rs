use plyphon::{
    AddAction, Event, InputRef, Options, ROOT_GROUP_ID, Rate, Reply, SynthDef, UnitSpec, engine,
};

fn c(value: f32) -> InputRef {
    InputRef::Constant(value)
}

fn u(unit: u32) -> InputRef {
    InputRef::Unit { unit, output: 0 }
}

fn level_def(name: &str, level: f32) -> SynthDef {
    SynthDef {
        name: name.into(),
        params: vec![],
        units: vec![
            UnitSpec::new("DC", Rate::Audio, vec![c(level)], 1),
            UnitSpec::new("Out", Rate::Audio, vec![c(0.), u(0)], 0),
        ],
    }
}

#[test]
fn free_all_and_deep_free_detach_nodes_before_notifying() {
    for deep in [false, true] {
        let (mut ctl, mut nrt, mut world) = engine(Options::default());
        ctl.add_synthdef(level_def("child", 1.));
        let group = ctl.new_group(ROOT_GROUP_ID, AddAction::Tail).unwrap();
        let a = ctl.synth_new("child", group, AddAction::Tail).unwrap();
        let nested = ctl.new_group(group, AddAction::Tail).unwrap();
        let b = ctl.synth_new("child", nested, AddAction::Tail).unwrap();
        let c = ctl.synth_new("child", group, AddAction::Tail).unwrap();
        if deep {
            ctl.deep_free(group).unwrap();
        } else {
            ctl.free_all(group).unwrap();
        }
        world.fill(&mut [0.; 64], 1);
        let ended: Vec<_> = std::iter::from_fn(|| nrt.poll())
            .filter_map(|event| match event {
                Event::NodeEnded(info) => {
                    assert_eq!(
                        (info.parent, info.prev, info.next, info.head, info.tail),
                        (-1, -1, -1, -1, -1)
                    );
                    Some(info.node)
                }
                _ => None,
            })
            .collect();
        // Group_DeleteAll and Group_DeepFreeGraphs compiled from SC_Group.cpp at ad64eee.
        assert_eq!(
            ended,
            if deep {
                vec![a, b, c]
            } else {
                vec![a, b, nested, c]
            }
        );
    }
}

#[test]
fn dump_runs_active_children_and_ignores_paused_group_dumps() {
    let (mut ctl, mut nrt, mut world) = engine(Options::default());
    ctl.add_synthdef(level_def("one", 1.));
    ctl.add_synthdef(level_def("two", 2.));
    let group = ctl.new_group(ROOT_GROUP_ID, AddAction::Tail).unwrap();
    let a = ctl.synth_new("one", group, AddAction::Tail).unwrap();
    let nested = ctl.new_group(group, AddAction::Tail).unwrap();
    ctl.synth_new("two", nested, AddAction::Tail).unwrap();
    let mut block = [0.; 64];
    world.fill(&mut block, 1);
    assert_eq!(block, [3.; 64]);
    ctl.node_run(nested, false).unwrap();
    ctl.dump_tree(group, false).unwrap();
    ctl.dump_tree(group, true).unwrap();
    ctl.dump_tree(nested, false).unwrap();
    world.fill(&mut block, 1);
    assert_eq!(block, [1.; 64]);
    // The compiled scsynth traversal prints the active child and paused group once.
    let nodes: Vec<_> = std::iter::from_fn(|| nrt.poll_reply())
        .filter_map(|reply| match reply {
            Reply::DumpHeader { group } | Reply::DumpFooter { group } => Some((group, 0)),
            Reply::DumpRow { node, depth, .. } => Some((node, depth)),
            _ => None,
        })
        .collect();
    assert_eq!(nodes, [(group, 0), (a, 1), (nested, 1), (group, 0)]);
    world.fill(&mut block, 1);
    assert_eq!(block, [1.; 64]);
    assert!(nrt.poll_reply().is_none());
}

#[test]
fn duty_runs_both_done_actions_when_duration_and_level_end_together() {
    let (mut ctl, mut nrt, mut world) = engine(Options::default());
    ctl.add_synthdef(SynthDef {
        name: "duty".into(),
        params: vec![],
        units: vec![
            UnitSpec::new("Dseq", Rate::Demand, vec![c(1.), c(0.)], 1),
            UnitSpec::new("Dseq", Rate::Demand, vec![c(1.), c(1.)], 1),
            UnitSpec::new("Duty", Rate::Audio, vec![u(0), c(0.), c(10.), u(1)], 1),
            UnitSpec::new("Out", Rate::Audio, vec![c(0.), u(2)], 0),
        ],
    });
    ctl.add_synthdef(level_def("successor", 2.));
    let first = ctl
        .synth_new("duty", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    let next = ctl
        .synth_new("successor", ROOT_GROUP_ID, AddAction::Tail)
        .unwrap();
    let mut block = [0.; 64];
    world.fill(&mut block, 1);
    assert_eq!(block, [1.; 64]);
    let paused: Vec<_> = std::iter::from_fn(|| nrt.poll())
        .filter_map(|event| match event {
            Event::NodePaused(info) => Some(info.node),
            _ => None,
        })
        .collect();
    // Node_SetRun installs Graph_NullFirstCalc on the first pause and Node_NullCalc on the second.
    assert_eq!(paused, [next, next]);
    world.fill(&mut block, 1);
    assert_eq!(block, [0.; 64]);
    assert!(
        std::iter::from_fn(|| nrt.poll())
            .any(|event| matches!(event, Event::NodeEnded(info) if info.node == first))
    );
}
