//! The node tree - plyphon's port of scsynth's `Node`/`Group`/`Graph` hierarchy.
//!
//! Nodes live in a fixed-capacity slotmap allocated once at construction, so linking, unlinking, and
//! moving on the audio thread is O(1) pointer (index) manipulation with no allocation. Client node
//! ids map to slot indices through a pre-reserved [`HashMap`] that never rehashes while the node
//! count stays within capacity. Synths removed from the tree are handed back to the caller (through a
//! pre-allocated sink, so freeing even a whole group allocates nothing) for it to reclaim each
//! graph's pool block on the audio thread.
//!
//! This is plyphon's take on scsynth's pooled `Node`s + `mNodeLib`: scsynth `World_Alloc`s each
//! `Node` from the rt-pool and frees it on death; plyphon instead collapses that into one contiguous
//! fixed slab here, so node create/free is O(1) and never touches an allocator. Only the variable-
//! size, churning per-instance *state* is pooled (inside each [`Graph`]'s own `Region`).

use alloc::vec::Vec;

use hashbrown::HashMap;

use crate::command::{NodeNotify, Reply};
use crate::graph::{Block, Graph, Pool};
use plyphon_unit::unit::{DoneAction, NodeOp, NodeOpKind};

/// Where to place a node relative to a target, mirroring scsynth's `addAction` codes.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum AddAction {
    /// Prepend to the target *group*'s children (`addToHead`, code 0).
    Head,
    /// Append to the target *group*'s children (`addToTail`, code 1).
    Tail,
    /// Immediately before the target *node*, among its siblings (`addBefore`, code 2).
    Before,
    /// Immediately after the target *node*, among its siblings (`addAfter`, code 3).
    After,
    /// Replace the target *node*: the new node takes its exact slot, and the target - with its whole
    /// subtree - is freed (`addReplace`, code 4). Unlike the others this is not a plain placement: it
    /// frees a node, so it runs through the dedicated replace path, not `resolve_placement`.
    Replace,
}

/// A resolved placement: where a node is to be linked, by slot index.
#[derive(Copy, Clone)]
enum Placement {
    /// Head of the group at this index.
    Head(u32),
    /// Tail of the group at this index.
    Tail(u32),
    /// Before the node at `node`, within its parent `group`.
    Before { group: u32, node: u32 },
    /// After the node at `node`, within its parent `group`.
    After { group: u32, node: u32 },
}

/// A node state change handed back to the caller, in the order scsynth's `Node_StateMsg` sends them.
pub enum NodeChange {
    /// A node removed by a free: its tree position captured at the moment of removal (for `/n_end`,
    /// sent before `Node_Remove`) and, for a synth, the graph whose pool block the caller reclaims via
    /// `dealloc`.
    End(NodeNotify, Option<Graph>),
    /// A node the walk resumed (`true`, `/n_on`) or paused (`false`, `/n_off`), and its position then.
    Run(bool, NodeNotify),
}

/// A node's calc function - scsynth's `Node::mCalcFunc`, which decides what the walk does with it.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum Calc {
    /// `Graph_FirstCalc`: construct every unit, then calc. Every new synth starts here.
    First,
    /// `Graph_NullFirstCalc`: construct every unit, then pause. A synth paused before its first block.
    NullFirst,
    /// `Graph_Calc` or `Group_Calc`.
    Run,
    /// `Graph_CalcTrace` or `Group_CalcTrace`: calc once with a `/n_trace` dump, then `Run`.
    Trace,
    /// One traversal with a tree dump, then `Group_Calc`.
    DumpTree(bool),
    /// `Node_NullCalc`: paused.
    Null,
    /// `Node_Delete`, which `Node_End` sets: the walk deletes the node when it next reaches it.
    Delete,
}

/// A slot in the node arena.
enum Slot {
    Free,
    Node(Node),
}

/// A tree node: its client id, sibling links, calc function, and kind.
struct Node {
    id: i32,
    parent: Option<u32>,
    prev: Option<u32>,
    next: Option<u32>,
    calc: Calc,
    kind: NodeKind,
}

/// A node is either a group (with a child list) or a synth.
enum NodeKind {
    Synth(Graph),
    Group {
        head: Option<u32>,
        tail: Option<u32>,
    },
}

/// A fixed-capacity tree of groups and synths rooted at a top group.
pub struct NodeTree {
    slots: Vec<Slot>,
    free: Vec<u32>,
    id_map: HashMap<i32, u32>,
    root_id: i32,
    root_index: u32,
    /// Live synth count (scsynth's `mNumGraphs`), maintained O(1) on add/free so `NumRunningSynths`
    /// can read it without an O(nodes) scan. Always equals `counts().0`.
    synth_count: usize,
    /// The indents of scsynth's `Group_DumpNodeTree` and `Group_DumpNodeTreeAndControls`, each a
    /// function-static `tabCount`.
    dump_tabs: [u32; 2],
}

/// Push a dump record if `reserve` slots stay free after it. Returns whether it was pushed.
fn push_dump(out: &mut Vec<Reply>, record: Reply, reserve: usize) -> bool {
    let room = out.len() + reserve < out.capacity();
    if room {
        out.push(record);
    }
    room
}

impl NodeTree {
    /// Create a tree sized for `max_nodes` (including the root group, created with id `root_id`).
    pub fn new(max_nodes: usize, root_id: i32) -> Self {
        let capacity = max_nodes.max(1);
        let mut slots = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            slots.push(Slot::Free);
        }
        // Pop order yields 0, 1, 2, ...; the root takes index 0.
        let mut free: Vec<u32> = (0..capacity as u32).rev().collect();
        let root_index = free.pop().expect("capacity >= 1");
        slots[root_index as usize] = Slot::Node(Node {
            id: root_id,
            parent: None,
            prev: None,
            next: None,
            calc: Calc::Run,
            kind: NodeKind::Group {
                head: None,
                tail: None,
            },
        });
        let mut id_map = HashMap::with_capacity(capacity);
        id_map.insert(root_id, root_index);
        NodeTree {
            slots,
            free,
            id_map,
            root_id,
            root_index,
            synth_count: 0,
            dump_tabs: [0; 2],
        }
    }

    /// Live synth count (scsynth's `mNumGraphs`), O(1). Equals [`counts`](Self::counts)`.0`.
    pub(crate) fn running_synths(&self) -> usize {
        self.synth_count
    }

    /// The root group's client id.
    pub fn root_id(&self) -> i32 {
        self.root_id
    }

    /// Link a freshly built graph into the tree at `target`/`action`.
    ///
    /// On failure (a live node already holds `id` - scsynth's `kSCErr_DuplicateNodeID` - an
    /// unresolvable placement, or the tree is full) the graph is returned so the caller can
    /// reclaim its pool block.
    pub(crate) fn add_synth(
        &mut self,
        id: i32,
        graph: Graph,
        target: i32,
        action: AddAction,
    ) -> Result<(), Graph> {
        if self.id_map.contains_key(&id) {
            return Err(graph);
        }
        let placement = match self.resolve_placement(target, action) {
            Some(p) => p,
            None => return Err(graph),
        };
        let idx = match self.free.pop() {
            Some(i) => i,
            None => return Err(graph),
        };
        self.slots[idx as usize] = Slot::Node(Node {
            id,
            parent: None,
            prev: None,
            next: None,
            calc: Calc::First,
            kind: NodeKind::Synth(graph),
        });
        self.id_map.insert(id, idx);
        self.link_at(idx, placement);
        self.synth_count += 1;
        Ok(())
    }

    /// Create an empty group at `target`/`action`. Returns `false` if it could not be added,
    /// including when a live node already holds `id` (scsynth's `/g_new` tolerates the duplicate
    /// as an idempotent no-op: the existing node stays, nothing new is created).
    pub fn add_group(&mut self, id: i32, target: i32, action: AddAction) -> bool {
        if self.id_map.contains_key(&id) {
            return false;
        }
        let placement = match self.resolve_placement(target, action) {
            Some(p) => p,
            None => return false,
        };
        let idx = match self.free.pop() {
            Some(i) => i,
            None => return false,
        };
        self.slots[idx as usize] = Slot::Node(Node {
            id,
            parent: None,
            prev: None,
            next: None,
            calc: Calc::Run,
            kind: NodeKind::Group {
                head: None,
                tail: None,
            },
        });
        self.id_map.insert(id, idx);
        self.link_at(idx, placement);
        true
    }

    /// Replace `target` with the freshly built synth `graph` (scsynth's `/s_new` `addReplace`): the
    /// new synth `id` takes `target`'s exact slot, and `target` (with its subtree) is freed into
    /// `sink`. The new node keeps its own `id`. On failure (a live node already holds `id`, target
    /// unknown, target is the root, or the tree is full) the graph is returned for reclamation and
    /// nothing is freed. The duplicate check precedes the vacate (scsynth's `Node_New` runs before
    /// `Node_Replace`), so replacing a node with its own id fails rather than half-applying.
    pub(crate) fn replace_with_synth(
        &mut self,
        id: i32,
        graph: Graph,
        target: i32,
        sink: &mut Vec<NodeChange>,
    ) -> Result<(), Graph> {
        if self.id_map.contains_key(&id) {
            return Err(graph);
        }
        let Some((idx, group, prev, next)) = self.vacate_for_replace(target, sink) else {
            return Err(graph);
        };
        self.slots[idx as usize] = Slot::Node(Node {
            id,
            parent: None,
            prev: None,
            next: None,
            calc: Calc::First,
            kind: NodeKind::Synth(graph),
        });
        self.id_map.insert(id, idx);
        self.insert(idx, group, prev, next);
        self.synth_count += 1;
        Ok(())
    }

    /// Replace `target` with a fresh empty group `id` (scsynth's `/g_new` `addReplace`): the new group
    /// takes `target`'s slot, and `target` (with its subtree) is freed into `sink`. Returns `false`
    /// if a live node already holds `id`, `target` is unknown, is the root, or the tree is full (in
    /// which case nothing is freed - the duplicate check precedes the vacate).
    pub fn replace_with_group(&mut self, id: i32, target: i32, sink: &mut Vec<NodeChange>) -> bool {
        if self.id_map.contains_key(&id) {
            return false;
        }
        let Some((idx, group, prev, next)) = self.vacate_for_replace(target, sink) else {
            return false;
        };
        self.slots[idx as usize] = Slot::Node(Node {
            id,
            parent: None,
            prev: None,
            next: None,
            calc: Calc::Run,
            kind: NodeKind::Group {
                head: None,
                tail: None,
            },
        });
        self.id_map.insert(id, idx);
        self.insert(idx, group, prev, next);
        true
    }

    /// Free `target` (and its subtree) and reserve a free slot for a replacement to take its place,
    /// returning `(new slot, parent group, prev sibling, next sibling)` - the position `target`
    /// vacated. `None` if `target` is unknown, is the root, or the tree is full; nothing is freed in
    /// that case (the slot is reserved *before* the free, mirroring scsynth's `Graph_New`-then-
    /// `Node_Replace`, so a full tree fails the replace rather than half-applying it). The replaced
    /// node's `/n_end` reports `-1` links: `target` is unlinked before it is destroyed, just as
    /// scsynth's `Node_Replace` nulls the links before deleting the node.
    fn vacate_for_replace(
        &mut self,
        target: i32,
        sink: &mut Vec<NodeChange>,
    ) -> Option<(u32, u32, Option<u32>, Option<u32>)> {
        let target_idx = match self.id_map.get(&target) {
            Some(&i) if i != self.root_index => i,
            _ => return None,
        };
        let idx = self.free.pop()?;
        let group = self
            .node_parent(target_idx)
            .expect("a non-root node always has a parent group");
        let prev = self.node_prev(target_idx);
        let next = self.node_next(target_idx);
        // Free the replaced node first - unlinked (so its `/n_end` reports `-1`, scsynth's
        // `Node_Replace`), which also releases its id, so the replacement may even reuse it.
        self.unlink(target_idx);
        self.destroy(target_idx, sink);
        Some((idx, group, prev, next))
    }

    /// Move an existing node to `target`/`action` (scsynth's `/g_head`/`/g_tail`/`/n_before`/
    /// `/n_after`/`/n_order`). Returns `false` if the node or placement is invalid, or the move would
    /// put a group inside its own subtree.
    pub fn move_node(&mut self, id: i32, target: i32, action: AddAction) -> bool {
        let node_idx = match self.id_map.get(&id) {
            Some(&i) if i != self.root_index => i,
            _ => return false,
        };
        let placement = match self.resolve_placement(target, action) {
            Some(p) => p,
            None => return false,
        };
        // A node cannot be placed relative to itself, nor moved into itself or its own descendant.
        if let Placement::Before { node, .. } | Placement::After { node, .. } = placement
            && node == node_idx
        {
            return false;
        }
        let dest = self.dest_group(placement);
        if dest == node_idx || self.is_descendant(dest, node_idx) {
            return false;
        }
        self.unlink(node_idx);
        self.link_at(node_idx, placement);
        true
    }

    /// Free node `id`, deeply: a synth is removed; a group is removed along with its whole subtree.
    /// Every removed node is pushed to `sink` (its id, and its boxed synth if it was one) for the
    /// caller to drop and notify off the audio thread. The root is never freed. Returns whether the
    /// node existed.
    pub fn free_node(&mut self, id: i32, sink: &mut Vec<NodeChange>) -> bool {
        if id == self.root_id {
            return false;
        }
        let idx = match self.id_map.get(&id) {
            Some(&i) => i,
            None => return false,
        };
        self.free_at(idx, sink);
        true
    }

    /// Free every node in group `id` (deeply), leaving the group itself empty (scsynth's
    /// `/g_freeAll`). Returns whether the group existed.
    pub fn free_all(&mut self, id: i32, sink: &mut Vec<NodeChange>) -> bool {
        let group_idx = match self.id_map.get(&id) {
            Some(&i) if self.is_group(i) => i,
            _ => return false,
        };
        self.free_all_at(group_idx, sink);
        true
    }

    /// Free every *synth* in group `id` and its subgroups, leaving the group structure intact
    /// (scsynth's `/g_deepFree`). Returns whether the group existed.
    pub fn deep_free(&mut self, id: i32, sink: &mut Vec<NodeChange>) -> bool {
        let group_idx = match self.id_map.get(&id) {
            Some(&i) if self.is_group(i) => i,
            _ => return false,
        };
        self.deep_free_group(group_idx, sink);
        true
    }

    /// Apply `f` to node `id` if it is a synth, or to each synth below it in order if it is a group,
    /// as scsynth's `Node_SetControl` and `Node_MapControl` recurse through groups
    /// (SC_Node.cpp:200-252).
    pub(crate) fn each_synth_mut(&mut self, id: i32, f: &mut impl FnMut(&mut Graph)) {
        if let Some(&idx) = self.id_map.get(&id) {
            self.each_synth_at(idx, f);
        }
    }

    fn each_synth_at(&mut self, idx: u32, f: &mut impl FnMut(&mut Graph)) {
        if let Slot::Node(Node {
            kind: NodeKind::Synth(graph),
            ..
        }) = &mut self.slots[idx as usize]
        {
            return f(graph);
        }
        let mut cur = self.group_links(idx).0;
        while let Some(child) = cur {
            cur = self.node_next(child);
            self.each_synth_at(child, f);
        }
    }

    /// Read-only access to the synth with client id `id` (for `/s_get`). `None` if no such synth.
    pub(crate) fn synth(&self, id: i32) -> Option<&Graph> {
        let idx = *self.id_map.get(&id)?;
        self.synth_ref(idx)
    }

    /// Describe node `id`'s tree position (for `/n_query` and the node-lifecycle notifications).
    /// `None` if no such node.
    pub(crate) fn node_info(&self, id: i32) -> Option<NodeNotify> {
        let idx = *self.id_map.get(&id)?;
        Some(self.node_info_at(idx))
    }

    /// Describe the node at slot `idx` (its client id read from the slot). Sibling/parent links that
    /// point at an already-freed (`Slot::Free`) slot read back as `-1`, which is exactly what scsynth
    /// reports during a teardown - a removed predecessor leaves `-1` behind.
    fn node_info_at(&self, idx: u32) -> NodeNotify {
        let parent = self.opt_id(self.node_parent(idx));
        let prev = self.opt_id(self.node_prev(idx));
        let next = self.opt_id(self.node_next(idx));
        let (is_group, head, tail) = if self.is_group(idx) {
            let (h, t) = self.group_links(idx);
            (1, self.opt_id(h), self.opt_id(t))
        } else {
            (0, -1, -1)
        };
        NodeNotify {
            node: self.node_id(idx),
            parent,
            prev,
            next,
            is_group,
            head,
            tail,
        }
    }

    /// Live `(synths, groups, ugens)` counts for `/status` (groups includes the root). A bounded scan
    /// over the slot arena; `/status` is infrequent, so this beats maintaining live counters.
    pub(crate) fn counts(&self) -> (usize, usize, usize) {
        let (mut synths, mut groups, mut ugens) = (0, 0, 0);
        for slot in &self.slots {
            if let Slot::Node(node) = slot {
                match &node.kind {
                    NodeKind::Synth(graph) => {
                        synths += 1;
                        ugens += graph.num_units();
                    }
                    NodeKind::Group { .. } => groups += 1,
                }
            }
        }
        (synths, groups, ugens)
    }

    /// Stream the subtree rooted at group `group` into `out` in pre-order (for `/g_queryTree`),
    /// emitting one [`Reply::QueryTreeNode`] per node (a synth then adds [`Reply::QueryTreeSynth`] and,
    /// when `flag`, one [`Reply::QueryTreeControl`] per control). No-op if `group` is unknown or not a
    /// group. Capped at `out`'s capacity so an adversarial tree can never reallocate on the audio
    /// thread (a capped dump is still well-formed - header + partial body + end).
    pub(crate) fn query_tree(
        &self,
        group: i32,
        flag: bool,
        pool: &Pool,
        buf_len: usize,
        out: &mut Vec<Reply>,
    ) {
        let Some(&idx) = self.id_map.get(&group) else {
            return;
        };
        if self.is_group(idx) {
            self.emit_subtree(idx, flag, pool, buf_len, out);
        }
    }

    /// Run the tree for one block from the root group's calc function (scsynth's `World_Run`). Freed
    /// nodes, and the nodes done actions and `Pause` units pause or resume, stream into `changes` in
    /// notification order.
    pub(crate) fn process(&mut self, block: &mut Block<'_>, changes: &mut Vec<NodeChange>) {
        self.node_calc(self.root_index, block, changes);
    }

    /// Call the calc function of the node at `idx`. A group calcs its children head to tail, each
    /// one's successor read before it runs (scsynth's `Group_Calc`).
    fn node_calc(&mut self, idx: u32, block: &mut Block<'_>, changes: &mut Vec<NodeChange>) {
        let Slot::Node(node) = &self.slots[idx as usize] else {
            return;
        };
        match (node.calc, &node.kind) {
            (Calc::Null, _) => {}
            // `Node_Delete` leaves the root group (id 0) as it is, calc function included.
            (Calc::Delete, _) => {
                if idx != self.root_index {
                    self.free_at(idx, changes);
                }
            }
            // `Group_CalcDumpTree` and `Group_CalcDumpTreeAndControls`.
            (Calc::DumpTree(flag), NodeKind::Group { .. }) => {
                self.dump_group(idx, flag, block, changes);
                self.set_calc(idx, Calc::Run);
            }
            (calc, NodeKind::Group { head, .. }) => {
                let mut cur = *head;
                while let Some(child) = cur {
                    cur = self.node_next(child);
                    self.node_calc(child, block, changes);
                }
                // `Group_CalcTrace` ends by installing `Group_Calc`, over any end or pause of the
                // group its children requested.
                if calc == Calc::Trace {
                    self.set_calc(idx, Calc::Run);
                }
            }
            (calc, NodeKind::Synth(_)) => self.graph_calc(idx, calc, block, changes),
        }
    }

    /// scsynth's `Group_DumpNodeTree` (`flag` false) or `Group_DumpNodeTreeAndControls`: print each
    /// child, ask a running child group to dump the same way, then call the child's calc. Each
    /// function keeps its own static indent, which prints the header and footer at zero.
    fn dump_group(
        &mut self,
        idx: u32,
        flag: bool,
        block: &mut Block<'_>,
        changes: &mut Vec<NodeChange>,
    ) {
        let tabs = flag as usize;
        let group = self.node_id(idx);
        if self.dump_tabs[tabs] == 0 {
            push_dump(block.tree_dump, Reply::DumpHeader { group }, 0);
        }
        self.dump_tabs[tabs] += 1;
        let mut cur = self.group_links(idx).0;
        while let Some(child) = cur {
            cur = self.node_next(child);
            self.dump_row(child, flag, self.dump_tabs[tabs], block);
            if let Some(node) = self.node_mut(child)
                && node.calc == Calc::Run
                && matches!(node.kind, NodeKind::Group { .. })
            {
                node.calc = Calc::DumpTree(flag);
            }
            self.node_calc(child, block, changes);
        }
        self.dump_tabs[tabs] -= 1;
        if self.dump_tabs[tabs] == 0 {
            push_dump(block.tree_dump, Reply::DumpFooter { group }, 0);
        }
    }

    /// One dumped child: its row, then its controls if `flag` and it is a synth.
    fn dump_row(&self, idx: u32, flag: bool, depth: u32, block: &mut Block<'_>) {
        let graph = self.synth_ref(idx);
        let controls = match (flag, graph) {
            (false, _) => -1,
            (true, graph) => graph.map_or(0, |g| g.num_params() as i32),
        };
        let row = Reply::DumpRow {
            node: self.node_id(idx),
            depth,
            def: graph.map_or(-1, |g| g.def_id() as i32),
            controls,
        };
        // Leave room for the footers of both dump functions.
        if !push_dump(block.tree_dump, row, 2) {
            return;
        }
        for index in 0..controls.max(0) as usize {
            let graph = graph.expect("only a synth has controls");
            let control = Reply::DumpControl {
                value: graph.control_value(block.pool, index).unwrap_or(0.0),
                map: graph.control_map(block.pool, index, block.audio.block_size),
            };
            push_dump(block.tree_dump, control, 2);
        }
    }

    /// Schedule the dump only while the group is running its ordinary calc.
    pub(crate) fn dump_tree(&mut self, id: i32, flag: bool) {
        if let Some(&idx) = self.id_map.get(&id)
            && self.is_group(idx)
            && let Some(node) = self.node_mut(idx)
            && node.calc == Calc::Run
        {
            node.calc = Calc::DumpTree(flag);
        }
    }

    /// Run the synth at `idx` for one block from its calc function, then apply the node ops its units
    /// emitted in unit order, around the calc function change scsynth makes (SC_Graph.cpp:668-700,
    /// 760-796): `Graph_FirstCalc` and `Graph_NullFirstCalc` set it once every constructor has run,
    /// `Graph_CalcTrace` once the block is done.
    fn graph_calc(
        &mut self,
        idx: u32,
        calc: Calc,
        block: &mut Block<'_>,
        changes: &mut Vec<NodeChange>,
    ) {
        block.running_synths = self.synth_count;
        block.prev_group_synths = self.group_synths(self.node_prev(idx));
        block.next_group_synths = self.group_synths(self.node_next(idx));
        let Slot::Node(Node {
            id,
            kind: NodeKind::Synth(graph),
            ..
        }) = &mut self.slots[idx as usize]
        else {
            return;
        };
        // A synth paused twice before its first block reaches `Run` unconstructed, and scsynth then
        // calls calc functions its units never set (undefined behaviour). `Graph::process`
        // constructs them first.
        let ctor_ops = graph.process(block, *id, calc != Calc::NullFirst, calc == Calc::Trace);
        for i in 0..ctor_ops {
            self.node_op(idx, block.node_ops[i], changes);
        }
        match calc {
            Calc::First => self.set_calc(idx, Calc::Run),
            Calc::NullFirst => self.set_calc(idx, Calc::Null),
            _ => {}
        }
        for i in ctor_ops..block.node_ops.len() {
            self.node_op(idx, block.node_ops[i], changes);
        }
        if calc == Calc::Trace {
            self.set_calc(idx, Calc::Run);
        }
        block.node_ops.clear();
    }

    /// Apply a node op a unit of the synth at `idx` emitted: its done action, or a `Free`/`Pause` of
    /// the node with the op's id, if there is one (scsynth's `SC_GetNode`).
    fn node_op(&mut self, idx: u32, op: NodeOp, changes: &mut Vec<NodeChange>) {
        let target = self.id_map.get(&op.node).copied();
        match op.kind {
            NodeOpKind::Done(action) => self.done_action(idx, action, changes),
            NodeOpKind::Free => self.end(target),
            NodeOpKind::Run(run) => self.node_set_run(target, run, changes),
        }
    }

    /// Free the node at slot `idx` and its whole subtree (a synth, or a group), pushing each removed
    /// node to `sink` with its position captured at removal. The surviving parent/siblings are
    /// repaired *afterwards*, mirroring scsynth's `Node_Dtor` (state message, *then* `Node_Remove`):
    /// the freed node's own `/n_end` reports its real position because it is still linked when its
    /// position is captured.
    fn free_at(&mut self, idx: u32, sink: &mut Vec<NodeChange>) {
        let parent = self.node_parent(idx);
        let prev = self.node_prev(idx);
        let next = self.node_next(idx);
        self.destroy(idx, sink);
        self.repair_parent(parent, prev, next, idx);
    }

    /// Free every node in the group at slot `group_idx` (deeply), leaving the group itself empty.
    fn free_all_at(&mut self, group_idx: u32, sink: &mut Vec<NodeChange>) {
        let mut cur = self.group_links(group_idx).0;
        while let Some(child) = cur {
            let next = self.node_next(child);
            if let Some(node) = self.node_mut(child) {
                // Group_DeleteAll detaches each child before Node_Delete.
                node.parent = None;
                node.prev = None;
                node.next = None;
            }
            self.destroy(child, sink);
            cur = next;
        }
        self.set_group_links(group_idx, None, None);
    }

    /// Apply done action `action` of a unit of the synth at `idx` - scsynth's `Unit_DoneAction`
    /// (SC_Node.cpp:377-480). `Node_End` marks a node for the walk to delete; `Group_DeleteAll` and
    /// `Group_DeepFreeGraphs` free a neighbouring group's nodes at once.
    fn done_action(&mut self, idx: u32, action: DoneAction, changes: &mut Vec<NodeChange>) {
        let prev = self.node_prev(idx);
        let next = self.node_next(idx);
        if !matches!(
            action,
            DoneAction::Nothing
                | DoneAction::PauseSelf
                | DoneAction::FreeAllInGroup
                | DoneAction::FreeGroup
        ) {
            self.set_calc(idx, Calc::Delete);
        }
        match action {
            DoneAction::Nothing | DoneAction::FreeSelf => {}
            DoneAction::PauseSelf => self.node_set_run(Some(idx), false, changes),
            DoneAction::FreeSelfAndPrev => self.end(prev),
            DoneAction::FreeSelfAndNext => self.end(next),
            DoneAction::FreeSelfAndFreeAllPrev => self.free_group_or_end(prev, false, changes),
            DoneAction::FreeSelfAndFreeAllNext => self.free_group_or_end(next, false, changes),
            DoneAction::FreeSelfToHead => self.end_from(prev, false),
            DoneAction::FreeSelfToTail => self.end_from(next, true),
            DoneAction::FreeSelfPausePrev => self.node_set_run(prev, false, changes),
            DoneAction::FreeSelfPauseNext => self.node_set_run(next, false, changes),
            DoneAction::FreeSelfAndDeepFreePrev => self.free_group_or_end(prev, true, changes),
            DoneAction::FreeSelfAndDeepFreeNext => self.free_group_or_end(next, true, changes),
            DoneAction::FreeAllInGroup => {
                let head = self.node_parent(idx).and_then(|g| self.group_links(g).0);
                self.end_from(head, true);
            }
            DoneAction::FreeGroup => self.end(self.node_parent(idx)),
            DoneAction::FreeSelfResumeNext => self.node_set_run(next, true, changes),
        }
    }

    /// `Group_DeleteAll` of `node`, or `Group_DeepFreeGraphs` if `deep`, if it is a group, else
    /// `Node_End`.
    fn free_group_or_end(&mut self, node: Option<u32>, deep: bool, changes: &mut Vec<NodeChange>) {
        match node {
            Some(group) if self.is_group(group) && deep => self.deep_free_group(group, changes),
            Some(group) if self.is_group(group) => self.free_all_at(group, changes),
            _ => self.end(node),
        }
    }

    /// `Node_End` of `node` and of every sibling after it (`forward`) or before it.
    fn end_from(&mut self, mut cur: Option<u32>, forward: bool) {
        while let Some(node) = cur {
            cur = match forward {
                true => self.node_next(node),
                false => self.node_prev(node),
            };
            self.end(Some(node));
        }
    }

    /// scsynth's `Node_End`, if there is a node: the walk deletes it when it next reaches it.
    fn end(&mut self, idx: Option<u32>) {
        if let Some(idx) = idx {
            self.set_calc(idx, Calc::Delete);
        }
    }

    fn set_calc(&mut self, idx: u32, calc: Calc) {
        if let Some(node) = self.node_mut(idx) {
            node.calc = calc;
        }
    }

    /// Mark node `id` for a one-block `/n_trace`, if it is running (scsynth's `Graph_Trace` and
    /// `Group_Trace`).
    pub(crate) fn trace(&mut self, id: i32) {
        if let Some(&idx) = self.id_map.get(&id)
            && let Some(node) = self.node_mut(idx)
            && node.calc == Calc::Run
        {
            node.calc = Calc::Trace;
        }
    }

    /// scsynth's `Node_SetRun`, if there is a node, queueing the `/n_on` or `/n_off` it sends.
    /// Notifications past the tree's capacity are dropped, so `changes` never grows.
    fn node_set_run(&mut self, idx: Option<u32>, run: bool, changes: &mut Vec<NodeChange>) {
        if let Some(idx) = idx
            && self.set_run_at(idx, run)
            && changes.len() < self.slots.len()
        {
            changes.push(NodeChange::Run(run, self.node_info_at(idx)));
        }
    }

    /// scsynth's `Node_SetRun` (SC_Node.cpp:262-283): returns whether it changed the node's calc
    /// function, and so sends `/n_on` or `/n_off`. Resuming only undoes `Node_NullCalc`, so a synth
    /// paused before its first block stays paused, and a deleted node stays deleted; pausing undoes
    /// `Node_Delete`.
    fn set_run_at(&mut self, idx: u32, run: bool) -> bool {
        let Some(node) = self.node_mut(idx) else {
            return false;
        };
        node.calc = match (run, node.calc) {
            (true, Calc::Null) => Calc::Run,
            (true, _) | (false, Calc::Null) => return false,
            (false, Calc::First) => Calc::NullFirst,
            (false, _) => Calc::Null,
        };
        true
    }

    /// Set node `id`'s run state (pausing when `run` is false), as scsynth's `Node_SetRun` does.
    /// Returns the id if that sends `/n_on` or `/n_off`.
    pub fn set_run(&mut self, id: i32, run: bool) -> Option<i32> {
        let idx = *self.id_map.get(&id)?;
        self.set_run_at(idx, run).then_some(id)
    }

    /// Resolve a `target`/`action` to a concrete [`Placement`], or `None` if it is invalid (a
    /// head/tail target that is not a group, a before/after target with no parent, or an unknown id).
    fn resolve_placement(&self, target: i32, action: AddAction) -> Option<Placement> {
        let target_idx = *self.id_map.get(&target)?;
        match action {
            AddAction::Head => self
                .is_group(target_idx)
                .then_some(Placement::Head(target_idx)),
            AddAction::Tail => self
                .is_group(target_idx)
                .then_some(Placement::Tail(target_idx)),
            AddAction::Before => self.node_parent(target_idx).map(|group| Placement::Before {
                group,
                node: target_idx,
            }),
            AddAction::After => self.node_parent(target_idx).map(|group| Placement::After {
                group,
                node: target_idx,
            }),
            // Replace is not a plain placement (it frees the target); see `replace_with_synth` /
            // `replace_with_group`. A move command that is handed Replace thus resolves to nothing.
            AddAction::Replace => None,
        }
    }

    /// The group a placement lands a node in.
    fn dest_group(&self, placement: Placement) -> u32 {
        match placement {
            Placement::Head(group) | Placement::Tail(group) => group,
            Placement::Before { group, .. } | Placement::After { group, .. } => group,
        }
    }

    /// Whether `idx` is `ancestor` or sits anywhere below it.
    fn is_descendant(&self, idx: u32, ancestor: u32) -> bool {
        let mut cur = self.node_parent(idx);
        while let Some(p) = cur {
            if p == ancestor {
                return true;
            }
            cur = self.node_parent(p);
        }
        false
    }

    /// Link `node_idx` into the tree per `placement`.
    fn link_at(&mut self, node_idx: u32, placement: Placement) {
        match placement {
            Placement::Head(group) => {
                let (head, _) = self.group_links(group);
                self.insert(node_idx, group, None, head);
            }
            Placement::Tail(group) => {
                let (_, tail) = self.group_links(group);
                self.insert(node_idx, group, tail, None);
            }
            Placement::Before { group, node } => {
                let prev = self.node_prev(node);
                self.insert(node_idx, group, prev, Some(node));
            }
            Placement::After { group, node } => {
                let next = self.node_next(node);
                self.insert(node_idx, group, Some(node), next);
            }
        }
    }

    /// Insert `node_idx` into `group_idx` between siblings `prev` and `next` (either may be `None`,
    /// making it the group's new head/tail).
    fn insert(&mut self, node_idx: u32, group_idx: u32, prev: Option<u32>, next: Option<u32>) {
        if let Some(node) = self.node_mut(node_idx) {
            node.parent = Some(group_idx);
            node.prev = prev;
            node.next = next;
        }
        match prev {
            Some(p) => {
                if let Some(pn) = self.node_mut(p) {
                    pn.next = Some(node_idx);
                }
            }
            None => {
                let (_, tail) = self.group_links(group_idx);
                self.set_group_links(group_idx, Some(node_idx), tail);
            }
        }
        match next {
            Some(n) => {
                if let Some(nn) = self.node_mut(n) {
                    nn.prev = Some(node_idx);
                }
            }
            None => {
                let (head, _) = self.group_links(group_idx);
                self.set_group_links(group_idx, head, Some(node_idx));
            }
        }
    }

    /// Delete descendants first, then emit this node's end notification before removing its slot.
    fn destroy(&mut self, idx: u32, sink: &mut Vec<NodeChange>) {
        if self.is_group(idx) {
            self.free_all_at(idx, sink);
        }
        let info = match &self.slots[idx as usize] {
            Slot::Node(_) => self.node_info_at(idx),
            Slot::Free => return,
        };
        self.id_map.remove(&info.node);
        let slot = core::mem::replace(&mut self.slots[idx as usize], Slot::Free);
        self.free.push(idx);
        let synth = match slot {
            Slot::Node(Node {
                kind: NodeKind::Synth(synth),
                ..
            }) => Some(synth),
            _ => None,
        };
        if synth.is_some() {
            self.synth_count = self.synth_count.saturating_sub(1);
        }
        sink.push(NodeChange::End(info, synth));
    }

    /// Free every synth in `group_idx` and its subgroups, keeping the groups.
    fn deep_free_group(&mut self, group_idx: u32, sink: &mut Vec<NodeChange>) {
        let mut cur = self.group_links(group_idx).0;
        while let Some(child) = cur {
            let next = self.node_next(child);
            if self.is_group(child) {
                self.deep_free_group(child, sink);
            } else {
                // Group_DeepFreeGraphs calls Node_Remove before Node_Delete.
                self.unlink(child);
                self.destroy(child, sink);
            }
            cur = next;
        }
    }

    fn is_group(&self, idx: u32) -> bool {
        matches!(
            &self.slots[idx as usize],
            Slot::Node(Node {
                kind: NodeKind::Group { .. },
                ..
            })
        )
    }

    fn node_parent(&self, idx: u32) -> Option<u32> {
        match &self.slots[idx as usize] {
            Slot::Node(node) => node.parent,
            Slot::Free => None,
        }
    }

    fn node_prev(&self, idx: u32) -> Option<u32> {
        match &self.slots[idx as usize] {
            Slot::Node(node) => node.prev,
            Slot::Free => None,
        }
    }

    fn node_next(&self, idx: u32) -> Option<u32> {
        match &self.slots[idx as usize] {
            Slot::Node(node) => node.next,
            Slot::Free => None,
        }
    }

    fn group_links(&self, idx: u32) -> (Option<u32>, Option<u32>) {
        match &self.slots[idx as usize] {
            Slot::Node(Node {
                kind: NodeKind::Group { head, tail },
                ..
            }) => (*head, *tail),
            _ => (None, None),
        }
    }

    /// The client id of the node at slot `idx`, or `-1` if the slot is free.
    fn node_id(&self, idx: u32) -> i32 {
        match &self.slots[idx as usize] {
            Slot::Node(node) => node.id,
            Slot::Free => -1,
        }
    }

    /// Translate an optional slot index to a client id, `-1` for `None`.
    fn opt_id(&self, idx: Option<u32>) -> i32 {
        idx.map(|i| self.node_id(i)).unwrap_or(-1)
    }

    /// Read-only access to the synth at slot `idx` (for the `/g_queryTree` walk).
    fn synth_ref(&self, idx: u32) -> Option<&Graph> {
        match &self.slots[idx as usize] {
            Slot::Node(Node {
                kind: NodeKind::Synth(graph),
                ..
            }) => Some(graph),
            _ => None,
        }
    }

    /// Direct child count of the group at slot `idx` (head -> next chain).
    /// The synths in `node`'s subtree if it is a group, else `0`.
    fn group_synths(&self, node: Option<u32>) -> usize {
        let Some(group) = node.filter(|&n| self.is_group(n)) else {
            return 0;
        };
        let mut count = 0;
        let mut cur = self.group_links(group).0;
        while let Some(child) = cur {
            count += match self.is_group(child) {
                true => self.group_synths(Some(child)),
                false => 1,
            };
            cur = self.node_next(child);
        }
        count
    }

    fn count_children(&self, idx: u32) -> i32 {
        let mut cur = self.group_links(idx).0;
        let mut n = 0;
        while let Some(c) = cur {
            n += 1;
            cur = self.node_next(c);
        }
        n
    }

    /// Pre-order emit of the subtree at slot `idx` into `out` (see [`query_tree`](Self::query_tree)).
    /// Stops pushing once `out` is at capacity, so it never reallocates on the audio thread.
    fn emit_subtree(
        &self,
        idx: u32,
        flag: bool,
        pool: &Pool,
        buf_len: usize,
        out: &mut Vec<Reply>,
    ) {
        if out.len() >= out.capacity() {
            return;
        }
        let row = out.len();
        self.emit_tree_node(idx, flag, pool, buf_len, out);
        if self.is_group(idx) {
            if let Reply::QueryTreeNode { num_children, .. } = &mut out[row] {
                *num_children = self.count_children(idx);
            }
            let mut cur = self.group_links(idx).0;
            while let Some(child) = cur {
                cur = self.node_next(child);
                self.emit_subtree(child, flag, pool, buf_len, out);
            }
        }
    }

    fn emit_tree_node(
        &self,
        idx: u32,
        flag: bool,
        pool: &Pool,
        buf_len: usize,
        out: &mut Vec<Reply>,
    ) {
        if out.len() >= out.capacity() {
            return;
        }
        let graph = self.synth_ref(idx);
        out.push(Reply::QueryTreeNode {
            node: self.node_id(idx),
            num_children: if graph.is_some() { -1 } else { 0 },
        });
        if let Some(graph) = graph {
            if out.len() >= out.capacity() {
                return;
            }
            let nparams = if flag { graph.num_params() } else { 0 };
            out.push(Reply::QueryTreeSynth {
                num_controls: nparams as i32,
            });
            for p in 0..nparams {
                if out.len() >= out.capacity() {
                    return;
                }
                out.push(Reply::QueryTreeControl {
                    index: p as i32,
                    value: graph.control_value(pool, p).unwrap_or(0.0),
                    map: graph.control_map(pool, p, buf_len),
                });
            }
        }
    }

    fn set_group_links(&mut self, idx: u32, head: Option<u32>, tail: Option<u32>) {
        if let Slot::Node(Node {
            kind: NodeKind::Group { head: h, tail: t },
            ..
        }) = &mut self.slots[idx as usize]
        {
            *h = head;
            *t = tail;
        }
    }

    fn node_mut(&mut self, idx: u32) -> Option<&mut Node> {
        match &mut self.slots[idx as usize] {
            Slot::Node(node) => Some(node),
            Slot::Free => None,
        }
    }

    fn unlink(&mut self, node_idx: u32) {
        let (parent, prev, next) = match self.node_mut(node_idx) {
            Some(node) => (node.parent, node.prev, node.next),
            None => return,
        };
        self.repair_parent(parent, prev, next, node_idx);
        if let Some(node) = self.node_mut(node_idx) {
            node.parent = None;
            node.prev = None;
            node.next = None;
        }
    }

    /// Repair a surviving parent and siblings after the node at `idx` leaves its sibling chain -
    /// scsynth's `Node_Remove`. `idx`'s own links are deliberately *not* touched (it may already be a
    /// freed slot, as in [`free_at`](Self::free_at)); only the live neighbours that `prev`/`next`/
    /// `parent` point to are fixed up.
    fn repair_parent(
        &mut self,
        parent: Option<u32>,
        prev: Option<u32>,
        next: Option<u32>,
        idx: u32,
    ) {
        if let Some(p) = prev
            && let Some(pn) = self.node_mut(p)
        {
            pn.next = next;
        }
        if let Some(nx) = next
            && let Some(nn) = self.node_mut(nx)
        {
            nn.prev = prev;
        }
        if let Some(g) = parent {
            let (mut head, mut tail) = self.group_links(g);
            if head == Some(idx) {
                head = next;
            }
            if tail == Some(idx) {
                tail = prev;
            }
            self.set_group_links(g, head, tail);
        }
    }
}
